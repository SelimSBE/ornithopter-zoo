# Crow hardware: build guide

> **This design has never been built or flown.** These instructions are
> the intended sequence, written from the CAD and the calculations in
> DESIGN.md; nobody has followed them yet. Expect fit problems, and build
> and bench-test the gearbox with one wing first (DESIGN.md 15) before
> printing everything. Write down what you change.

Units: mm, g, deg. "Left" = the bird's left (+y). Part names are the CAD
modules in `cad/parts/` and the STL files in `print/`. Pictures:
`img/assembly_exploded.png` (where everything goes),
`img/closeup_gearbox.png`, `img/closeup_shoulder.png`,
`img/closeup_outer_wing.png`, `img/closeup_tail.png`,
`img/linkage_diagram.png`, `img/wiring_diagram.png`.

## 0. Safety (read first)

* **LiPo**: charge on a LiPo charger in balance mode, on a non-flammable
  surface, never unattended; store at storage voltage in a LiPo bag; never
  use a puffed, dented or hot pack; disconnect the battery before touching
  the mechanism. Have a bucket of sand nearby when charging.
* **Pinch points**: the gearbox, the conrods and the wing roots develop up to
  6 N m at the crank; the yokes and conrods sweep through the space
  under the shoulders. Keep fingers,
  hair, loose clothing and wires out. Never hold the bird by the wings or
  shoulders with the battery connected.
* **Restrained testing**: all powered tests on the bench happen with the
  body clamped in a vice or a cradle screwed to the bench, wings free to
  flap without touching anything, and the battery switched through an
  arming switch or a plug you can reach without crossing the wings.
* **Eye protection**: wear safety glasses for every powered test and for
  cutting carbon (carbon splinters and dust: cut wet or with a mask, wash
  hands). A blade or a gear tooth that breaks at the 5.6 Hz cap is a projectile.
* Set the ESC current limit (22 A) and the 5.6 Hz flap-rate cap and a low throttle limit on the
  transmitter **before** the first power-up.

## 1. Tools and consumables

* FDM printer, bed >= 220 x 220 mm, height >= 250 mm (every part fits;
  `le_panel_hand` lies diagonally), 0.4 mm nozzle, a hardened nozzle if you
  print PA-CF.
* Filament: PETG (~0.25 kg), foaming LW-PLA (~0.1 kg); optional PA or PA-CF
  for the gears (bench) and the front plate.
* Fine-tooth saw or rotary tool with a cut-off disc (carbon tube, steel rod),
  files, 120-400 grit paper, a 3 mm and a 5 mm reamer (or drills), 8 mm and
  12 mm drill for bearing seats.
* Hex keys / screwdrivers for M2 and M3, small pliers, round-nose pliers for
  Z-bends, a 6 mm and a 9.5 mm mandrel (drill shanks) for the twist springs.
* Soldering iron, heat shrink, multimeter.
* Adhesives: thin and medium CA, 5-minute epoxy (spar sockets), 30-minute
  epoxy (stubs and axles if loose), double-sided tape (film), threadlocker
  (grub screws), light grease (gears; plastic-safe).
* Scale (0.1 g), calipers, protractor or digital angle gauge, a CG balance
  jig (two blunt points at the CG line).
* A bench power supply with a current readout (or the FC's current log)
  for the bench tests; a tachometer or the ESC telemetry.

## 2. Print, cut and machine list (in the order you need the parts)

`python -m hardware.crow.cad.build` regenerates `print/` and
`data/printed_parts.json`; this table is written from that file. Mirrored
parts have a `_R` STL: make one of each. Times are a rough class from
`cad/build_mass.py` (not a slicer estimate): about 19.6 h of printing
for the printed pieces; 47 pieces in all. Masses are estimates for the
stated settings (cut and machined parts: solid); weigh every part and note it.

Materials (redesign, STRUCTURAL.md): the load path of the flap drive and the
wing root is **PA-CF** (carbon-filled nylon, dried before printing, 0.12 mm
layers, hardened nozzle); the gearbox plates are **cut** from 2 mm CF plate
(front plate, shoulder frame) and 2 mm G10 (rear plate) from the STL outline
(routing service, or by hand from a 1:1 print of the outline); the hinge-stub
bosses are small **aluminium 6061-T6** turnings. Print orientation is given
per part in the notes: the rule is that the main load lies in the layers;
where it cannot (yoke beam torsion, spar-bearing pocket ring) STRUCTURAL.md
checks it against the interlayer strength.

| # | file(s) | material | layer / walls / infill (printed) | supports | qty | size mm (bed) | g each (est.) | time each | notes |
|---|---|---|---|---|---|---|---|---|---|
| 1 | gearbox_rear_plate.stl | G10 | cut from sheet | none | 1 | 81 x 62 x 2 | 10.0 | - | 2 mm G10/FR4 glass-epoxy sheet, cut and drilled from this outline. Carries the rear ends of the fixed output axles (redesign: the axles are supported in both plates), the MR105 of the intermediate shaft and the motor. Keel bonded through. |
| 2 | gearbox_front_plate.stl | CF-plate | cut from sheet | none | 1 | 81 x 98 x 2 | 13.0 | - | 3 mm carbon-fibre plate (woven, quasi-isotropic), cut from this outline (DXF from the STL section) with a diamond burr / fine saw and drilled; wear a mask, cut wet. Was printed PETG (failed: interlayer). The rear hinge stubs are held by the PA-CF stub_boss_rear parts bolted to its front face; the keel tube is bonded through it. |
| 3 | gear_stage1.stl | AL-7075 | machined (CNC service) | none | 1 | 49 x 49 x 8 | 10.9 | - | 7075-T6 m0.5 96T spur gear (gear service: hobbed or wire-cut), hard anodised, flat 1.2 mm web (the fibre clutch washers bear on its faces at r 8-14), bored 5.1 mm (runs free on the shaft, greased). The POM gear missed contact and life targets (STRUCTURAL.md). |
| 4 | stub_boss_rear.stl + stub_boss_rear_R.stl | AL-6061 | turned + milled | none | 2 | 18 x 12 x 10 | 3.0 | - | Mirrored pair. aluminium 6061-T6 (turned + milled flange). Print standing on the flange (stub axis vertical): the hoop stress round the stub lies in the layers. Two M2 bolts through the plate. |
| 5 | gear_output.stl + gear_output_R.stl | AL-7075 | machined (CNC service) | none | 2 | 44 x 44 x 14 | 23.6 | - | One left, one right (mirror). 7075-T6, teeth hobbed or wire-cut (gear service), hard anodised after machining, run greased. Pin holes and lock hole drilled to the drawing angles. Press the brass sleeve through the boss, then the bearings. A printed PA-CF gear is a bench mock-up only (life ~1 h, STRUCTURAL.md). |
| 6 | conrod.stl + conrod_R.stl | AL-7075 | machined (CNC service) | none | 2 | 63 x 40 x 5 | 10.1 | - | Machined from 5 mm 7075-T6 plate (2D profile: waterjet / CNC, then ream the eyes). Two identical rods (the right one is turned over: `conrod_R.stl` is its mirror image, the same profile). Big-end eye 9 mm radius (2.5 mm wall round the F695ZZ), small end 10 mm: the narrower big end keeps 1.5 mm from the other wing's crank pin, which passes beside it (DESIGN.md 5.2). Bond the F695ZZ bearings into the eyes (flanges on opposite faces). The PA-CF rod missed the eye-lug life target (STRUCTURAL.md). |
| 7 | yoke.stl + yoke_R.stl | AL-7075 | machined (CNC service) | none | 2 | 30 x 68 x 62 | 37.5 | - | Left and right are NOT mirror images: the right yoke's clevis cheeks sit 6.5 mm further forward (`params.CONROD_STAGGER`), to straddle the staggered right conrod (its front cheek runs into the servo cradle, whose rear wall is cut away inside the conrod gap); `yoke_R.stl` is its own model. Machined from 7075-T6 (3-axis CNC service, two set-ups; the STL is the machining model). Bearing pockets H7, lever-pin bore reamed. The printed PA-CF version could not reach the 30 h life (STRUCTURAL.md): print it only as a fit mock-up. |
| 8 | cartridge_cap.stl + cartridge_cap_R.stl | PA-CF | 0.12 / 5 / 100 % | none | 2 | 21 x 21 x 19 | 1.8 | 0.3 h, S | Pair (tube cap on the left yoke, plunger on the right). PA-CF, standing on the disc (axis vertical). The eye lug is in the layers. |
| 9 | spar_horn.stl | PA-CF | 0.12 / 5 / 100 % | none | 2 | 15 x 31 x 16 | 3.5 | 0.5 h, S | Same part both sides. PA-CF. Print standing (horn up): the horn bending lies in the layers. M2 x 10 screw + nut across the split; bond to the spar. |
| 10 | shoulder_front_frame.stl | CF-plate | cut from sheet | none | 1 | 54 x 98 x 2 | 8.0 | - | 2 mm carbon plate, cut and drilled from this outline. |
| 11 | stub_boss_front.stl + stub_boss_front_R.stl | AL-6061 | turned + milled | none | 2 | 18 x 12 x 7 | 2.1 | - | Mirrored pair. aluminium 6061-T6 (turned + milled flange). Print standing on the flange (stub axis vertical): the hoop stress round the stub lies in the layers. Two M2 bolts through the plate. |
| 12 | spar_splice.stl + spar_splice_R.stl | AL-7075 | machined (CNC service) | none | 2 | 18 x 66 x 12 | 6.3 | - | Mirrored pair. Machined from 7075-T6 (CNC service; the STL is the machining model). Both sockets bonded (abrade, structural epoxy, 0.1 mm bond line); check the sweep angle on the jig before the epoxy cures. |
| 13 | spar_end_fitting.stl + spar_end_fitting_R.stl | AL-7075 | machined (CNC service) | none | 2 | 26 x 40 x 8 | 3.5 | - | Mirrored pair. Machined from 7075-T6 (CNC service; the STL is the machining model): a printed PA-CF fitting missed the 30 h life (STRUCTURAL.md). Bond the spar (with its 4 x 2 plug) and the three quills with structural epoxy, quills fully home; mark 6-8. |
| 14 | blade_clip_arm.stl + blade_clip_arm_R.stl | PA-CF | 0.12 / 3 / 100 % | none | 2 | 31 x 156 x 13 | 2.4 | 0.4 h, S | One set of 4 clips per wing (left set + mirrored right set), printed in place flat on the bed; engrave or mark the blade number on each before separating. |
| 15 | blade_clip_hand.stl + blade_clip_hand_R.stl | PA-CF | 0.12 / 3 / 100 % | none | 2 | 27 x 12 x 9 | 0.6 | 0.2 h, S | One clip per wing (left + mirrored right), printed flat on the bed; mark the blade number (5). |
| 16 | le_panel_arm.stl + le_panel_arm_R.stl | LW-PLA | 0.2 / 1 / 0 % | none | 2 | 59 x 187 x 22 | 6.3 | 1.4 h, M | Mirrored pair. Print lying flat, foaming LW-PLA at the vendor's low-density temperature, 1 perimeter (vase-like), no infill. |
| 17 | le_panel_hand.stl + le_panel_hand_R.stl | LW-PLA | 0.2 / 1 / 0 % | none | 2 | 88 x 143 x 20 | 4.3 | 1.0 h, M | Mirrored pair. Follows the swept hand and the drawn leading edge (bulge at the bend). Butt-glue to le_panel_arm at the bend over the splice (10 mm film strap). |
| 18 | avionics_deck.stl | PETG | 0.2 / 2 / 15 % | none | 1 | 74 x 52 x 62 | 11.3 | 1.1 h, M | Print upside down (deck face on the bed). |
| 19 | tail_node.stl | PETG | 0.2 / 3 / 25 % | none | 1 | 53 x 45 x 34 | 10.0 | 1.0 h, M | Print on its side (web flat on the bed). |
| 20 | tail_carriage.stl | PETG | 0.16 / 3 / 25 % | tree, under the servo pockets | 1 | 64 x 25 x 44 | 11.1 | 1.1 h, M | Print upright (as drawn). |
| 21 | tail_fan_slider.stl | PETG | 0.12 / 3 / 60 % | none | 1 | 28 x 20 x 8 | 1.3 | 0.3 h, S | Print flat. Smooth the slots with a 1.2 mm drill. |
| 22 | tail_blade_root.stl | PA-CF | 0.12 / 3 / 100 % | none | 6 | 28 x 8 x 2 | 0.2 | 0.2 h, S | Print 7 (1 spare) flat. |
| 23 | fin_root.stl | PETG | 0.12 / 3 / 60 % | none | 1 | 18 x 8 x 14 | 1.0 | 0.2 h, S | Print on its side. |
| 24 | shell_nose.stl | LW-PLA | 0.2 / 2 / 0 % | none | 1 | 74 x 99 x 116 | 5.3 | 1.2 h, M | Print standing on its open end (vase-like, 2 perimeters); the 6.2 mm pitot port (probe 2 mm + FIT_MARGIN + 0.6 mm all round) is the tip. Two M2 screw holes each side at x 113.5 take the screws through the mid pieces' ring lips. |
| 25 | shell_mid_upper.stl | LW-PLA | 0.2 / 2 / 0 % | tree, inside the dome | 1 | 162 x 108 x 44 | 8.7 | 1.9 h, M | Canopy, x -40 -> 110 above z 8. Print dome-up on its rim (the split line). Ring lips 6 mm into the nose and the tail upper; two C-clips snap onto the keel tube at x -4 and 62. |
| 26 | shell_mid_lower.stl | LW-PLA | 0.2 / 2 / 0 % | tree, under the floor | 1 | 162 x 108 x 76 | 10.3 | 2.3 h, M | Belly, with the faired bulge under the gearbox and conrods. Print floor-up, standing on the split lip (STL flipped). Ring lips fore and aft, split lip 5 mm up inside the canopy, power-switch port on the left side. |
| 27 | shell_tail_upper.stl | LW-PLA | 0.2 / 2 / 0 % | tree, under the keel clip | 1 | 72 x 85 x 44 | 3.2 | 0.8 h, S | Tail top, x -112 -> -40. Print on its rim (the split line). Keel C-clip at x -46. |
| 28 | shell_tail_lower.stl | LW-PLA | 0.2 / 2 / 0 % | tree, under the floor | 1 | 72 x 85 x 51 | 3.5 | 0.9 h, S | Battery hatch, x -112 -> -40 below z 8, with the three cooling outlet slots. Print floor-up, standing on the split lip (STL flipped). Two M2 screws each side (x -95, -58). |

Make parts 1-11 first and build the gearbox + one-wing bench rig
(section 9.1) before printing the rest.

## 3. Cutting list (bought stock)

| item | stock | length / qty |
|---|---|---|
| arm spars | carbon tube 10 x 8 | 2 x 232 mm (hinge -> splice) |
| arm-spar plugs (bonded inside the arm spar: root, and outer end in the splice) | carbon tube 8 x 6 | 2 x 84 mm (root) + 2 x 35 mm (outer end) |
| keel | carbon tube 8 x 6 | 1 x 184 mm |
| hand spars | carbon tube 6 x 4 | 2 x 125 mm (splice -> spar-end fitting, r = 350 mm) |
| hand-spar plugs (bonded inside each end) | carbon tube 4 x 2 | 2 x 37 mm (splice end) + 2 x 30 mm (fitting end) |
| blade quills, blades 1-5 | carbon rod 1.5 mm | 2 x each of 189, 180, 166, 154, 172 mm |
| blade quills, blades 6-8 (socketed) | carbon rod 2.5 mm | 2 x each of 179, 181, 164 mm |
| tail quills | carbon rod 1 mm | 6 x 222 mm |
| intermediate shaft | 5 mm silver steel | 33.5 mm, two 0.5 mm flats (DD) over the stage-1 gear and pinion seats, two e-clip grooves; front end flush with the stage-2 pinion's front face (1 mm short of the left conrod) |
| output axles | 10 mm silver steel, bored 6 mm (left: bored blind from both ends, solid over x 10.5-21.5, one flat 1.4 mm from the axis over x 11-21) | 32.5 mm (left: rear plate -> front face of the gear) + 39 mm (right: -> front face of its forward hub boss); no crank cheek |
| flap hinge stubs | 5 mm silver steel | 2 x 19 mm (rear), 2 x 15 mm (front) |
| crank and lever pins | 5 mm hardened dowel | crank: 1 x 20 mm (left), 1 x 26.5 mm (right, staggered conrod); lever: 2 x 16 mm |
| other pins | 3 mm silver steel | spring-horn 2 x 12, tail pitch 30, fan pivot 20 mm; 1 mm steel cross pin 6 mm (flap-spring tube in the left eye end) |
| glide-lock pin | 2 mm steel | 12 mm |
| flap-spring cartridge (push-pull) | steel tube 3.5 x 2.6; 2.5 mm steel rod; 2 steel washers 18 x 1 (4 mm hole) | tube 57 mm (collar 1.3 mm at its tip, two 6 mm slots for the inner rod's cross pins); rod 62 mm, M2.5 thread 3 mm at the eye end, two 1 mm cross pins; washers flat and deburred |
| blades | 25 um PET film | 16 wing blades + 2 coverts (templates: section 6.3, `print/blade_templates.svg`) + 6 tail blades + fin |
| twist springs (blades 1-5 only) | music wire 0.9, 1.1 mm | per section 6.3 and DESIGN.md 6.4, 2 of each |

Deburr every cut; chamfer the ends of the steel rods so they press in
straight.

## 4. Fasteners and adhesives

| joint | method |
|---|---|
| bearings in printed seats | bond with retaining compound or a thin film of epoxy on the outer race (never on the balls); printed press fits relax (STRUCTURAL.md) |
| hinge stubs in the aluminium bosses, output axles in the plates | slip fit + 30-min epoxy (or retaining compound) |
| gearbox plates to each other | M3 screws through printed spacers (as drawn), M3 nuts |
| gearbox to keel, deck to keel, tail node to keel | M2 screws clamping the printed collars on the keel tube + a drop of CA after the CG is set |
| spar roots | 5-minute epoxy, roughen the tube with 120 grit first |
| spar splice, spar-end fitting, quills 6-8 in their sockets | structural (30-min or slower) epoxy, abraded tube, 0.1 mm bond line; cure on the jig |
| blade film to quill | thin double-sided tape along the quill, then a strip of clear tape |
| quills 1-5 into the clips | push fit + thin CA |
| pinions on shafts | grub screws with threadlocker, on a flat |
| shell pieces | lapped joints (6 mm ring lips at x -40 and 110, 5 mm split lip at z 8, 0.1 mm sliding gap) and 16 M2 x 6 nylon screws + nuts through the lips (DESIGN.md 8.1); the canopy and tail top also clip onto the keel tube |

## 5. Gearbox sub-assembly (`img/closeup_gearbox.png`, `img/linkage_diagram.png`)

1. Bond the two MR105ZZ bearings into the rear (G10) and front (CF)
   plates (intermediate-shaft seats, retaining compound). Press + bond the
   two **rear hinge stubs** (19 mm) through the front
   plate into the aluminium `stub_boss_rear` (two M2 bolts each through the
   plate).
2. Mount the motor on the rear plate (M3 on the 16/19 mm pattern), shaft
   pointing forward, with the 12T m0.5 pinion on it (grub screw on a flat,
   threadlocker).
3. **Slip clutch (F11, B13).** On the DD intermediate shaft, between the
   plates: e-clip, DD steel washer, fibre washer, **stage-1 gear (free on
   the shaft, 5.1 mm bore)**, fibre washer, DD steel washer, disc-spring
   stack, e-clip. The clamp force stays inside the shaft (between the two
   e-clips), not on the bearings. Pass the shaft through both plates; the
   12T m1.0 pinion goes on its front end (x 25-39).
   Check the stage-1 mesh with a paper strip. Close the plates with the
   spacers and M3 screws.
4. **B13: set the slip torque.** Lock the motor bell (a clamp on the bell,
   or the pinion held with a strip of wood), clamp a 100 mm torque arm to
   the left output gear and pull it with a spring scale: the clutch must
   slip at **5.6 N m at the crank**
   (56 N at 100 mm;
   1.03 N m at the
   intermediate shaft) +/-10 %: add or remove disc springs (or shims) until
   it does. Re-check after 10 min of running in (fibre washers
   bed in). The friction coefficient 0.25 is an estimate, so this bench
   setting is the real design value.
5. Press + bond the 6800ZZ into the output gears' hubs: two in the left gear
   (x 25-30 and 34-39), three in the right gear (x 25-30 and a pair at
   35.5-45.5, the pair reaching into its forward hub boss).
   Press + bond the 5 mm crank pin through the **full** gear boss at
   r = 14.5 mm (it does not turn there: the conrod bearing turns on it):
   **20 mm in the left gear, 26.5 mm in the right gear** (the right conrod
   runs 6.5 mm further forward). The pin is overhung (no crank cheek): it
   must sit square to the gear face (check with a square; 0.1 mm over its
   length at most) and be bonded with high-strength retaining compound. Glue the Hall magnet into the
   left gear. (The rigid wing has no fold drive: no eccentric pin.)
6. Fit the **fixed 10 mm output axles** (left 32.5 mm, right 39 mm) through
   the rear plate and the front plate, bonded in both plates; each ends flush
   with its gear's (the right: its hub boss's) front face, 1 mm behind its
   conrod. The left axle has a flat 1.4 mm from its axis over x 11-21
   (between the plates, where the stage-1 gear's tips pass 2.5 mm from its
   centre line; it is solid there): bond it with the flat facing the
   intermediate shaft and check by hand that the stage-1 gear turns free
   (about 1.1 mm at the tips). Slide the left gear on, meshing with the stage-2 pinion. **Time the gears** before
   fitting the right gear: left crank pin at theta = 11.27 deg (level
   downstroke, `img/linkage_diagram.png`), right gear the mirror image. A
   one-tooth error is 8.6 deg of crank phase between the wings.
7. Conrods (7075): bond one F695ZZ in each eye, flanges on opposite
   faces. Big eye onto the crank pin: the **left** rod sits on the left pin
   at x 40-45 (1 mm in front of the gear face), the **right** rod on the
   right pin at x 46.5-51.5. Retain each rod on its pin with a 5 mm e-clip
   (or a bonded collar) on the pin end in front of the bearing; there is no
   crank cheek. Turn the gears by hand: the right pin passes 1.5 mm from the
   left rod's big end near crank 180 deg (DESIGN.md 5.2).
8. Fit the Hall sensor and the glide-lock servo with its 2 mm
   pin in the guide on the front plate (the pin enters the left gear's rear
   face, 4 mm deep, at r = 17 mm, at the park angle).
9. Turn the motor by hand: the train must turn freely with no tight spot
   over a whole crank turn (28 motor turns).

## 6. Wings (left and right are mirror images; build both together)

### 6.1 Shoulder and yoke (`img/closeup_shoulder.png`)

1. Press (light interference, retaining compound) two F695ZZ into each 7075 yoke's hinge bores (flanges
   outboard) and two 6800ZZ into the spar housing
   (24 mm apart; the housing between them is an open cage).
2. Bond the 8 x 6 carbon plug
   inside the arm-spar root (epoxy, the plug ends 75 mm
   from the hinge; chamfer its outer end). Slide the spar through the
   outer bearing, the PA-CF **spar horn** (put into the cage from below,
   through its bottom window) and the inner bearing; clamp the horn with its
   M2 screw across the split arm below the ring (no hole in the spar) and
   bond it, pointing down at rigging incidence +6 deg. Retain the spar with
   a collar. Check: the horn turns +/-20 deg in the cage without touching.
3. Mount the incidence servo in the yoke cradle; link servo horn (6 mm) to
   spar horn (18 mm) with a 1 mm wire link adjusted so that **at servo
   centre the wing is at +6 deg** (section 7).
4. Hang the yoke on its rear stub and close with the CF
   `shoulder_front_frame`, its aluminium `stub_boss_front` and the front stub
   (15 mm). The yoke must swing freely through +40 / -45
   deg.
5. Conrod lever: the upper conrod eye goes **between the two clevis cheeks**
   of the yoke lever; push the 5 mm lever pin
   (16 mm) through both cheeks and the bearing. Pin centres
   47.5 mm (the part fixes it).
6. **Flap spring (F1), push-pull cartridge.** Thread, in this order, onto
   the 3.5 mm steel tube (bonded and cross-pinned in the LEFT eye end's
   neck): the left washer, the spring (music wire d 2.5, D 16, 10 coils,
   free length 46 mm), the right washer; the tube's tip collar holds the
   right washer from outside. Slide the 2.5 mm inner rod into the tube from
   the right, fit its two cross pins through the tube's slots (one just
   outboard of the LEFT washer, one just outboard of the RIGHT washer, the
   spring then preloaded 1 mm) and screw the rod into the RIGHT eye end until
   it bottoms on the pin hole (threadlocker). Pin the eye ends between the
   horn lugs under the two yokes (3 mm pins). Pull and push the pins by hand:
   the coil must compress both ways and stay centred. At the neutral
   (phi -8.6 deg) the preload is 12 N, with the wings level about 44 N; at
   the stroke ends up to
   161 N: **keep fingers out of the horns when moving a wing
   by hand.**

### 6.2 Arm, splice and outer wing (`img/closeup_outer_wing.png`)

The wing is rigid: there is no wrist joint. The arm spar and the hand spar
meet in a machined 7075 **spar splice** that holds the fixed 11.9 deg bend
of the drawn wing, and the hand spar ends at r = 350 mm (70 % of the
semi-span) in the **spar-end fitting**, which carries the quills of blades
6-8.

1. Bond the 8 x 6 outer-end plug (35 mm) inside the outer end of the arm
   spar and a 4 x 2 plug inside each end of the hand spar (37 mm at the
   splice end, 30 mm at the fitting end); epoxy, chamfer the inner ends.
2. On a flat jig drawn 1:1 from `img/planform_vs_sim.png` (or the STEP),
   bond the arm spar into the splice's arm socket (31 mm) and the hand
   spar into its hand socket (34 mm) with structural epoxy: the hand spar
   must sweep back **11.9 deg** in the wing plane and lie in the same plane
   as the arm spar. Let it cure on the jig.
3. Bond the spar-end fitting on the outer end of the hand spar (24 mm
   socket), its three quill bosses pointing aft-outboard and on the
   underside (the outer blades lie under blade 5).
4. Slide the arm clips (one printed set of 4 per wing) and the blade 5
   clip onto the spars at the stations of the table in 6.3; do not glue
   them: they must rotate. The blade 5 clip's tail steps down 2 mm so
   blade 5 lies under the arm blades.
5. Twist springs (blades 1-5): wind each spring on a mandrel 1 mm bigger
   than the spar, with the wire / mean diameter / coils of the table, legs
   15 mm. Slip it over the spar **inboard** of its clip (blade 1:
   **outboard**, the yoke's spar housing is right inboard of it), one leg in
   the clip's tab hole, the other into the leading-edge panel. Each blade
   sits at zero twist with the spring unloaded.
6. **Twist stops**: each clip's tab meets the leading-edge panel's notch
   edge at the stop angle of the table (1.5 x the design twist); file the
   notch to the angle with the blade in place. The springs never see more.
7. Slide the two leading-edge panels over the spars (`le_panel_arm` to the
   bend, `le_panel_hand` from the bend to just past the fitting, butt-joined
   over the splice with a 10 mm film strap) and glue them only to the
   splice, the fitting and the yoke collar (CA), not to the clips.

### 6.3 Blades: cutting templates

The blade outlines are the simulated crow's drawn feathers
(`ornizoo/visuals.py`, extracted by `calc/sim_planform.py` into
`data/sim_planform.json`, table `params.WING_FEATHERS`). Print
`print/blade_templates.svg` at **100 % (1:1, mm)**, check the 100 mm scale
bar, and cut the film on it with a new scalpel blade. Each template shows
the quill line and the clip end.

| blade | group | mount | angle from straight aft, outboard + (deg) | film length (mm) | max width (mm) | notch | tip point | quill d x length (mm) | spring wire / D / coils | twist stop (deg) |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | arm | clip at r 39.9 | 0.5 | 198 | 93.6 | 0.00 | 0.25 | 1.5 x 189 | 1.1 / 12.1 / 2.6 | +/-11 |
| 2 | arm | clip at r 90.6 | 1.1 | 189 | 93.6 | 0.00 | 0.25 | 1.5 x 180 | 0.9 / 11.9 / 2.6 | +/-16 |
| 3 | arm | clip at r 140.3 | 1.8 | 175 | 93.6 | 0.00 | 0.25 | 1.5 x 166 | 0.9 / 11.9 / 3.9 | +/-20 |
| 4 | arm | clip at r 189.2 | 3.0 | 162 | 93.6 | 0.00 | 0.25 | 1.5 x 154 | 0.9 / 11.9 / 3.6 | +/-25 |
| 5 | hand | clip at r 268.0 | 15.9 | 183 | 97.5 | 0.08 | 0.45 | 1.5 x 172 | 0.9 / 7.9 / 4.0 | +/-29 |
| 6 | hand | socket in spar-end fitting (r 338) | 20.4 | 182 | 77.1 | 0.25 | 0.45 | 2.5 x 179 | none (quill bonded) | - |
| 7 | hand | socket in spar-end fitting (r 345) | 39.8 | 180 | 99.7 | 0.42 | 0.45 | 2.5 x 181 | none (quill bonded) | - |
| 8 | hand | socket in spar-end fitting (r 352) | 57.6 | 157 | 79.2 | 0.50 | 0.45 | 2.5 x 164 | none (quill bonded) | - |

1. Tape each blade's quill along its quill line (marked on the template):
   1.5 mm rod for blades 1-5, projecting 22 mm at the root into the clip's
   socket; 2.5 mm rod for blades 6-8, projecting 14 mm into the fitting's
   socket.
2. Push quills 1-5 into the clips, blade 1 innermost; each blade lies on
   top of its outer neighbour on the arm, and blade 5 lies under the arm
   blades (the films overlap and slide on each other when the blades
   twist by different angles: check that no edge catches, and replace worn
   films).
3. **Blades 6-8**: bond the 2.5 mm quills fully home in the fitting's
   sockets with structural epoxy, each blade at the angle of the table
   (template on the jig). These blades do not twist on springs: they follow
   the wing's incidence (servo) and their films bend under load (DESIGN.md
   6.4).
4. **Covert** (template "covert"): bond its front edge under the
   leading-edge panels' trailing edge (4 mm tucked under it) from r = 30 mm
   along the arm, across the bend and over the fitting, lying over the blade
   roots; past the panel's end it runs to the drawn leading edge and is
   bonded to quills 6-8. Do not glue it to blades 1-5 (they must twist under
   it).
5. Check the twist by hand (section 9.1): with neighbouring blades at
   opposite stops no rigid part touches (`calc/sim_planform.py: rom_check()`
   predicts none).

## 7. Servo centres and linkage settings

Set every servo to its calibrated centre (1500 us, or the FC's trim) before
fixing horns.

| servo | at centre | horn | travel to check |
|---|---|---|---|
| S1, S2 incidence | wing chord at +6 deg to the keel (model `feather_neutral_deg` -84 with a 90 deg stroke plane) | 6 mm servo horn -> 18 mm spar horn (3:1) | +/-60 deg servo = +/-20 deg wing, no binding |
| S3 elevator | tail fan plane parallel to the keel (elevator 0) | 1:1 horn, pushrod ~ 30 mm | +/-30 deg; + = trailing edge up |
| S4 rudder | fin in the x-z plane | 1:1 horn | +/-30 deg; + = trailing edge left |
| S5 tail fan | slider in the middle of its 8 mm travel = tail_fan 1.0 (fan half-angle 32 deg) | 5 mm horn | half-angle 15 deg (0.6) to 45 deg (1.4) |
| S6 glide lock | pin out | direct | pin enters the left gear's hole only at theta = 11.27 deg |

Directions and mixing: CONTROL.md 2.

## 8. Fuselage, tail and electronics

1. Keel: clamp the gearbox collar at the front end (x 104), the deck
   collar in the middle, the tail node at the rear end (x -80; the node
   extends to the pitch hinge at x -112). Do not glue until balanced.
2. Tail (`img/closeup_tail.png`): stack the six blade roots on the 3 mm
   fan pivot pin in the carriage, quills and films fitted; fit the slider
   with its cam pins in the roots' slots; mount the fan servo and the
   rudder servo in the carriage pockets; fit the fin with its 1.5 mm carbon
   frame in `fin_root`; hang the carriage on the 3 mm pitch-hinge pin in
   the tail node and link it to the elevator servo (on the node).
3. Electronics (`img/wiring_diagram.png`): FC soft-mounted on the deck
   (vibration: the body shakes at the beat frequency), ESC, BEC, receiver,
   airspeed sensor on the deck; GPS under the canopy top, aft; pitot through
   the nose. Servo leads to the FC outputs S1-S6, ESC signal to the motor
   output (DShot with telemetry), Hall sensor to a digital input. Battery
   on the tray under the deck with a strap. Keep every lead clear of the
   conrods and yokes; tie down near the keel.
4. ESC set-up: 3S, motor-current limit **22 A**, flap-rate cap **5.6 Hz** in the firmware (CONTROL.md), motor direction so that the left
   output gear turns the way the CAD assumes: seen from the front, the left
   gear's crank pin moves from straight outboard (+y) toward the top (+z),
   and during that quarter turn the left wing goes **down** (it passes
   level, on the downstroke, at 11.27 deg). Check by hand before power-up,
   then confirm with a short pulse. The wrong direction reverses the
   wingbeat phase the controller expects.
5. Shells last (DESIGN.md 8.1): (a) belly (`shell_mid_lower`) up from below round
   the yokes; (b) canopy (`shell_mid_upper`) down
   over the gearbox, its C-clips snapped onto the keel at x -4 and 62,
   its rim inside the belly's split lip; two M2 screws each side at x -28
   and 20; (c) tail top, clip on the keel at x -46, over the mid pieces'
   aft ring lip; (d) battery hatch (`shell_tail_lower`) under it, two
   screws each side at x -95 and -58; (e) nose last, over the forward ring
   lips, pitot through its tip, two screws each side at x 113.5. Check the
   tail end: the tail node and carriage pass through the open end at
   x -112 with clearance at full elevator and rudder.
6. Service: battery swap = the two hatch screws each side (x -95, -58) and
   drop the hatch; the 74 mm pack is longer than the 72 mm hatch: lift its
   lead end in first, tilted, under the belly (the lead leaves the front end),
   then lay it on the deck rails and slide it back to the aft stop (x -105);
   strap it with the two straps; FC / receiver / GPS = canopy off (4 screws, unclip);
   gearbox = canopy and belly off, the wings stay on (the shoulder
   openings go round the yokes).

## 9. Bench tests (body clamped, safety glasses, battery through an arming plug)

### 9.1 Range of motion (no power to the motor)

* Turn the crank by hand through a full turn, measure phi with an angle
  gauge on the arm spar every 30 deg of crank: compare with
  `img/stroke_vs_sim.png` (peaks +33 / -38 deg). Left and right must match
  within 2 deg; if not, re-time the gears (5.5).
* Each servo through its full travel (section 7) with the wing at the top,
  middle and bottom of the stroke: no binding, no lead pulled.
* Twist: press each blade's trailing edge: it rotates on the spar against
  its spring and returns; it stops at the twist stop.

### 9.2 Restrained low-throttle flapping

* Throttle limit 20 % first. Spin up to ~2 Hz, then 3 Hz, for 10 s each.
  Listen for clicks (teeth), watch for flexing of the front plate and the
  yokes, feel the motor and gears for heat after each run.
* Log the motor eRPM (ESC telemetry): the speed ripple inside each beat is
  the key unknown (DESIGN.md 5.6).
* Then 4, 5 Hz. Stop at any tooth damage.

### 9.3 Current draw (compare with the predictions)

| test | predicted battery current (drivetrain only) | stop if |
|---|---|---|
| 3 Hz, wings fitted, still air | well under 2 A *(est.)* | > 3 A |
| 4.6 Hz (cruise frequency), still air | ~2.7 A mean, motor peaks to ~16 A *(predicted, DESIGN.md 5.5 at 10 m/s; still-air loads differ)* | > 5 A mean |
| 5.6 Hz (the cap), 2 s only | ~7 A mean, motor peaks ~22 A (at the limit) | gear noise, heat, clutch must NOT slip |
| 5.6 Hz, 3 min (thermal), shell on (DESIGN.md 8.1 cooling) | motor ~12 A rms *(predicted)* | motor can > 80 degC; ESC hot to the touch |

Static (no airflow) loads are not the flight loads, so these numbers check
for friction and binding, not the flight power. Repeat the cruise test with
the wing in an airflow if you have one (a car on a quiet road with the rig
on a roof mount, or a large fan) to check twist and power.

### 9.4 Endurance and gear life

* 30-60 min of cumulative 5 Hz running in 5-min runs; inspect the stage-1
  gear teeth after each run (printed bench gears are for this test only).
  Fit the machined 7075 gears, yokes, splices, spar-end fittings and conrods before any flight
  and repeat 30 min at the cap: inspect the anodised flanks every 10 min
  (the flank margin is the gears' weak point, STRUCTURAL.md 3).

## 10. Balancing to the CG

The design CG (the 74 mm pack at the aft stop of its tray, x -105 .. -31) is
16.5 mm ahead of and 3.1 mm above the simulator model's centre of mass, i.e.
the flap hinge is 13.5 mm ahead of and 16.9 mm above the CG. On the real
bird, measure from the **flap hinge line** (the centres of the front hinge
stubs):

* Target (with the recommended model.yaml values, DESIGN.md 12): the CG
  **15 mm behind the hinge line**, +/-3 mm. The design is 1.5 mm short of
  it (inside the tolerance) with the pack already at its aft stop.
* Trim with the battery: forward only (it slides on the deck rails up to
  about 10 mm, keeping its lead clear of the gearbox), which moves the CG
  forward by up to 0.7 mm (53 g x 10 mm / 753.9 g); keep it at the aft stop
  unless the bird is nose-light. Beyond that, ballast.
* Lateral: wings level on the balance jig with the wings at phi = 0 (Hall
  position, glide lock in); add tape weight to the light tip if needed.
* Weigh the finished bird: write the mass into your notes and compare with
  the 753.9 g budget (design budget limit 755 g); every 10 g over costs about 34 mN of climb thrust at the
  cap (DESIGN.md 10) and ~1.3 % endurance.

## 11. First-flight checklist

Only after sections 9 and 10 are complete and the firmware (CONTROL.md;
none exists today) passes its own bench tests.

1. Battery fully charged, strapped, CG checked with this battery.
2. Gear teeth inspected, grub screws marked and unmoved, no play in the
   yoke bearings, conrod pins retained.
3. All blades seated, twist stops present, no torn film; quills 6-8 tight
   in the fitting, no play at the splice.
4. Control check with the transmitter: aileron (incidence diff), elevator,
   rudder, tail fan all move the right way (CONTROL.md 2 signs).
5. Glide lock engages at the Hall position and releases before spin-up.
6. Range check on the radio; failsafe = motor stop + glide lock + neutral
   surfaces.
7. First hand-launched glides **with the crank parked** over grass, at
   about 9 m/s, to trim pitch (elevator around -5.5 deg in the model).
8. Then powered: launch at cruise throttle (5 Hz), level flight, gentle
   turns, land with the crank parked. Flight 1 no longer than 2 min.
9. Afterwards: check gear temperature, teeth, the front plate around the
   stubs, the conrod eyes, the splice and fitting bonds and the quill sockets.
10. Wind under 3 m/s for the first flights; no people within 30 m.
