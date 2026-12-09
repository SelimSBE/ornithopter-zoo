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
`img/closeup_wrist_fold.png`, `img/closeup_tail.png`,
`img/linkage_diagram.png`, `img/wiring_diagram.png`.

## 0. Safety (read first)

* **LiPo**: charge on a LiPo charger in balance mode, on a non-flammable
  surface, never unattended; store at storage voltage in a LiPo bag; never
  use a puffed, dented or hot pack; disconnect the battery before touching
  the mechanism. Have a bucket of sand nearby when charging.
* **Pinch points**: the gearbox, the conrods and the wing roots develop up to
  6 N m at the crank; the yokes and conrods sweep through the space
  under the shoulders; the hand folds with a 16 mm cable pull. Keep fingers,
  hair, loose clothing and wires out. Never hold the bird by the wings or
  shoulders with the battery connected.
* **Restrained testing**: all powered tests on the bench happen with the
  body clamped in a vice or a cradle screwed to the bench, wings free to
  flap without touching anything, and the battery switched through an
  arming switch or a plug you can reach without crossing the wings.
* **Eye protection**: wear safety glasses for every powered test and for
  cutting carbon (carbon splinters and dust: cut wet or with a mask, wash
  hands). A blade or a gear tooth that breaks at 7 Hz is a projectile.
* Set the ESC current limit (20 A) and a low throttle limit on the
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

## 2. Print list (in the order you need the parts)

`python -m hardware.crow.cad.build` regenerates `print/` and
`data/printed_parts.json`. Mirrored parts have a `_R` STL: print one of
each. Times are a rough class from `cad/build_mass.py` (not a slicer
estimate); total about 31 h for 51 pieces. Masses are estimates for the
stated settings; weigh every part and note it.

| # | file(s) | material | layer / walls / infill | supports | qty | print size mm (bed) | g each (est.) | time each | notes |
|---|---|---|---|---|---|---|---|---|---|
| 1 | gearbox_rear_plate.stl | PETG | 0.2 / 2 / 25 % | none | 1 | 81 x 62 x 7 (straight) | 9.1 | 0.9 h, S | Flat on the bed. Bearing seats are a light press fit; ream if tight. |
| 2 | gearbox_front_plate.stl | PETG | 0.2 / 3 / 35 % | none | 1 | 81 x 94 x 14 (straight) | 18.5 | 1.8 h, M | Highest-loaded printed frame part. Flat, 35 % gyroid; PA-CF if available. |
| 3 | gear_stage1.stl | PA or PETG | 0.12 / 4 / 100 % | none | 1 | 49 x 49 x 8 (straight) | 5.7 | 0.7 h, S | Bench only (DESIGN.md 13.3). Teeth up; D-bore for the shaft flat, M3 grub screw. |
| 4 | gear_output.stl + gear_output_R.stl | PA / PETG (bench); POM bought for flight | 0.12 / 4 / 100 % | none | 2 | 44 x 44 x 14 (straight) | 13.8 | 1.4 h, M | Left and right (mirror). Bench only unless PA-CF. |
| 5 | conrod.stl + conrod_R.stl | PETG | 0.16 / 4 / 100 % | none | 2 | 55 x 32 x 5 (straight) | 3.1 | 0.4 h, S | Flat. 683ZZ bearings pressed into both eyes. |
| 6 | yoke.stl + yoke_R.stl | PETG | 0.16 / 3 / 30 % | tree, under the servo cradle | 2 | 28 x 59 x 62 (straight) | 17.6 | 1.7 h, M | Lever plate flat on the bed (layers parallel to the lever). |
| 7 | spar_horn.stl | PETG | 0.12 / 4 / 100 % | none | 2 | 13 x 28 x 10 (straight) | 1.7 | 0.3 h, S | Same part both sides; horn up. |
| 8 | shoulder_front_frame.stl | PETG | 0.2 / 3 / 30 % | none | 1 | 54 x 94 x 8 (straight) | 11.7 | 1.2 h, M | Flat. |
| 9 | wrist_arm.stl + wrist_arm_R.stl | PETG | 0.12 / 4 / 80 % | none | 2 | 21 x 29 x 13 (straight) | 3.2 | 0.4 h, S | Pivot axis vertical. |
| 10 | wrist_hand.stl + wrist_hand_R.stl | PETG | 0.12 / 4 / 80 % | none | 2 | 41 x 31 x 9 (straight) | 4.1 | 0.5 h, S | Flat (tongue on the bed). Carries the fold horn. |
| 11 | blade_clip_arm.stl | PETG | 0.12 / 3 / 100 % | none | 8 | 28 x 6 x 11 (straight) | 0.6 | 0.2 h, S | Same part both wings; print 10 (spares). |
| 12 | blade_clip_hand.stl | PETG | 0.12 / 3 / 100 % | none | 8 | 26 x 6 x 8 (straight) | 0.6 | 0.2 h, S | Same part both wings; print 10. |
| 13 | le_panel_arm.stl + le_panel_arm_R.stl | LW-PLA | 0.2 / 1 / 0 % | none | 2 | 46 x 159 x 11 (straight) | 4.1 | 1.0 h, S | Foaming LW-PLA at its low-density temperature, 1 perimeter. |
| 14 | le_panel_hand.stl + le_panel_hand_R.stl | LW-PLA | 0.2 / 1 / 0 % | none | 2 | 43 x 228 x 8 (diagonal) | 4.5 | 1.1 h, M | Lay diagonally on the bed. |
| 15 | avionics_deck.stl | PETG | 0.2 / 2 / 15 % | none | 1 | 74 x 52 x 62 (straight) | 11.3 | 1.1 h, M | Upside down (deck face on the bed). |
| 16 | tail_node.stl | PETG | 0.2 / 3 / 25 % | none | 1 | 53 x 45 x 34 (straight) | 10.0 | 1.0 h, M | On its side (web flat). |
| 17 | tail_carriage.stl | PETG | 0.16 / 3 / 25 % | tree, under the servo pockets | 1 | 64 x 25 x 44 (straight) | 11.1 | 1.1 h, M | Upright, as drawn. |
| 18 | tail_fan_slider.stl | PETG | 0.12 / 3 / 60 % | none | 1 | 28 x 20 x 8 (straight) | 1.3 | 0.3 h, S | Flat; clean the cam slots with a 1.2 mm drill. |
| 19 | tail_blade_root.stl | PETG | 0.12 / 3 / 100 % | none | 6 | 28 x 8 x 2 (straight) | 0.2 | 0.2 h, S | Print 7 (1 spare), flat. |
| 20 | fin_root.stl | PETG | 0.12 / 3 / 60 % | none | 1 | 18 x 8 x 14 (straight) | 1.0 | 0.2 h, S | On its side. |
| 21 | shell_nose.stl | LW-PLA | 0.2 / 2 / 0 % | none | 1 | 77 x 77 x 116 (straight) | 5.4 | 1.3 h, M | Standing on its open end. |
| 22 | shell_mid_upper.stl | LW-PLA | 0.2 / 2 / 0 % | tree, inside the dome | 1 | 149 x 108 x 48 (straight) | 5.1 | 1.2 h, M | Dome up on its rim. |
| 23 | shell_mid_lower.stl | LW-PLA | 0.2 / 2 / 0 % | none | 1 | 148 x 108 x 70 (straight) | 7.0 | 1.6 h, M | Rim down. |
| 24 | shell_tail_cone.stl | LW-PLA | 0.2 / 2 / 0 % | none | 1 | 98 x 98 x 71 (straight) | 5.7 | 1.3 h, M | Standing on its wide end. |

Print parts 1-10 first and build the gearbox + one-wing bench rig
(section 9.1) before printing the rest.

## 3. Cutting list (bought stock)

| item | stock | length / qty |
|---|---|---|
| arm spars | carbon tube 8 x 6 | 2 x 196 mm |
| keel | carbon tube 8 x 6 | 1 x 184 mm |
| hand spars | carbon tube 5 x 3 | 2 x 251 mm |
| blade quills | carbon rod 1 mm | 16 x blade length (DESIGN.md 6.3) + 6 x 210 mm (tail) |
| intermediate shaft | 5 mm silver steel | 32 mm, one flat 0.5 mm deep for the stage-1 gear |
| output axles | 5 mm silver steel | 2 x 20 mm |
| flap hinge stubs | 5 mm silver steel | 4 x 12 mm |
| pins | 3 mm silver steel | crank 2 x 10, eccentric 2 x 10, lever 2 x 10, wrist 2 x 16, tail pitch 30, fan pivot 20 mm |
| blades | 25 um PET film | 16 wing blades + 6 tail blades (58 x 210) + fin |
| twist springs | music wire 0.7 / 0.8 / 0.9 / 1.0 mm | per DESIGN.md 6.4, 2 of each |

Deburr every cut; chamfer the ends of the steel rods so they press in
straight.

## 4. Fasteners and adhesives

| joint | method |
|---|---|
| bearings in printed seats | light press fit; if loose, a drop of medium CA on the outer race only (never let CA reach the balls) |
| hinge stubs and output axles in the plates | press fit + 30-min epoxy |
| gearbox plates to each other | M3 screws through printed spacers (as drawn), M3 nuts |
| gearbox to keel, deck to keel, tail node to keel | M2 screws clamping the printed collars on the keel tube + a drop of CA after the CG is set |
| spar roots, spar sockets in the wrist parts | 5-minute epoxy, roughen the tube with 120 grit first |
| blade film to quill | thin double-sided tape along the quill, then a strip of clear tape |
| quills into the clips | push fit + thin CA |
| pinions on shafts | grub screws with threadlocker, on a flat |
| shell pieces | 4 magnets for the canopy; the others with 3-4 small M2 screws into the deck / node |

## 5. Gearbox sub-assembly (`img/closeup_gearbox.png`, `img/linkage_diagram.png`)

1. Press the two MR105ZZ bearings into the rear and front plates
   (intermediate shaft seats). Press the two output axles into the front
   plate, the two rear hinge stubs into the front plate's top bosses.
2. Mount the motor on the rear plate (M3 on the 16/19 mm pattern), shaft
   pointing forward, with the 12T m0.5 pinion on it (grub screw on a flat,
   threadlocker). The pinion face sits between the plates (x 12-20).
3. Fit the stage-1 gear (96T) on the intermediate shaft's flat, grub screw.
   Pass the shaft through both plates; the 12T m1.0 pinion goes on the front
   end (x 25-39). Check the stage-1 mesh: a strip of paper run through the
   mesh should come out lightly marked, not cut. Close the plates with the
   spacers and M3 screws.
4. Press two MR85ZZ bearings into each output gear's hub, a 3 mm crank pin
   into each gear face at r = 14.5 mm, and a 3 mm eccentric pin at r = 8 mm,
   **63.7 deg ahead of the crank pin** in the gear's direction of rotation
   (the CAD hole is already there). Glue the Hall magnet into the left gear
   (its pocket).
5. Slide the left gear onto its axle meshing with the stage-2 pinion. Before
   fitting the right gear, **time the gears**: turn the left gear so its
   crank pin is at theta = 11.27 deg (just above "straight outboard", the
   level-downstroke position, `img/linkage_diagram.png`), and fit the right
   gear so its crank pin is the mirror image (11.27 deg above straight
   outboard on the right). A one-tooth error is 8.6 deg of crank phase
   between the wings: count teeth from the marks on the gear faces.
6. Retain the gears with washers and e-clips (or a printed cap screwed to
   the axle end). Grease all meshes lightly.
7. Fit the Hall sensor on the front plate facing the magnet's path, the
   glide-lock servo and its 2 mm pin guide on the front plate.
8. Turn the motor by hand: the train must turn freely with no tight spot
   over a whole crank turn (28 motor turns).

## 6. Wings (left and right are mirror images; build both together)

### 6.1 Shoulder and yoke (`img/closeup_shoulder.png`)

1. Press two MR85ZZ into each yoke's hinge bores and two MR128ZZ into the
   spar-root bore.
2. Epoxy the spar horn onto the arm spar root (18 mm horn, pointing down
   when the wing chord is at rigging incidence +6 deg, i.e. leading edge 6
   deg up from the keel line). Slide the spar through the MR128 pair; retain
   with a collar.
3. Mount the incidence servo in the yoke cradle; link servo horn (6 mm) to
   spar horn (18 mm) with a 1 mm wire link, about 20 mm long, adjusted so
   that **at servo centre the wing is at +6 deg** (section 7).
4. Hang the yoke on its rear stub (front plate) and close with the
   `shoulder_front_frame` and its two front stubs. The yoke must swing
   freely through +40 / -45 deg.
5. Conrod: 683ZZ in both eyes; one eye on the crank pin, one on the yoke
   lever pin (3 mm, 25.0 mm from the hinge axis). Pin centres 47.5 mm
   (the part fixes it).

### 6.2 Arm and hand

1. Epoxy `wrist_arm` onto the outer end of the arm spar and `wrist_hand`
   onto the root of the hand spar, both aligned with the spar's flat
   reference marks so the wrist pin is normal to the wing plane.
2. Join them with the 3 mm wrist pin; the hand must swing back freely
   0 -> 30 deg in the wing plane. Fit a light return spring (rubber band or
   a 0.3 mm wire spring) that holds the hand open (0 deg).
3. Slide the clips onto the spars at the stations in the CAD (blade 1-4
   on the arm, 5-8 on the hand); do not glue them: they must rotate.
4. Twist springs (DESIGN.md 6.4): wind each spring on a mandrel 1 mm
   bigger than the spar (9.5 mm for the arm, 6 mm for the hand), with the
   coil count from the table, legs 15 mm. Slip it over the spar beside its
   clip, one leg in the clip's tab hole, the other into the leading-edge
   panel. Each blade sits at zero twist with the spring unloaded.
5. Slide the leading-edge panels over the spars and glue them only to the
   wrist parts and the yoke collar (CA), not to the clips.
6. Add a twist stop on each clip (a 1 mm pin or a drop of epoxy on the panel)
   so a blade cannot twist more than 1.5 x its design amplitude (blade 8:
   about 43 deg; DESIGN.md 6.4). Not in the CAD yet.

### 6.3 Blades

1. Cut the film to the outlines (export from the CAD: the blade polygons
   are in `cad/geom.py: blade_outline`; or trace `img/assembly_top.png`
   scaled to the 950 mm span). Blade widths 64 mm (arm), 78 mm (hand),
   lengths 233 -> 162 mm.
2. Tape a 1 mm carbon quill along each blade's front edge, the quill
   projecting 10 mm at the root.
3. Push the quills into the clips, blade 1 innermost; each outer blade lies
   **on top** of its inner neighbour, 30 % overlap.

### 6.4 Fold cable (`img/closeup_wrist_fold.png`)

1. Anchor the cable housing on the front-plate tab at (y 31, z -3) and run
   it along the arm spar (zip ties every 50 mm) to the wrist.
2. Inner wire: Z-bend onto the eccentric pin on the output gear; at the
   hand, clamp it in the fold horn (30.6 mm from the wrist pin).
3. Set the length with the crank at the Hall position (theta = 11.27 deg):
   the hand must be fully open (0 deg) and the inner just taut. Turn the
   crank by hand: the hand must reach 30 +/- 2 deg at the top of the
   upstroke and return to 0.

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
4. ESC set-up: 2S, current limit 20 A, motor direction so that the left
   output gear turns the way the CAD assumes: seen from the front, the left
   gear's crank pin moves from straight outboard (+y) toward the top (+z),
   and during that quarter turn the left wing goes **down** (it passes
   level, on the downstroke, at 11.27 deg). Check by hand before power-up,
   then confirm with a short pulse. The wrong direction reverses the
   wingbeat phase the controller expects.
5. Shells last: belly, tail cone, nose, then the canopy on magnets.

## 9. Bench tests (body clamped, safety glasses, battery through an arming plug)

### 9.1 Range of motion (no power to the motor)

* Turn the crank by hand through a full turn, measure phi with an angle
  gauge on the arm spar every 30 deg of crank: compare with
  `img/stroke_vs_sim.png` (peaks +33 / -38 deg). Left and right must match
  within 2 deg; if not, re-time the gears (5.5).
* Hand fold 0 -> 30 deg in phase (peak at mid-upstroke).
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
| 5.1 Hz (cruise frequency), still air | 3-4 A mean, motor peaks to ~17 A *(est.: DESIGN.md 5.4 at 9 m/s; still air loads differ)* | > 6 A mean |
| 7 Hz, 2 s only | current-limited at 20 A peaks | gear noise, heat |

Static (no airflow) loads are not the flight loads, so these numbers check
for friction and binding, not the flight power. Repeat the cruise test with
the wing in an airflow if you have one (a car on a quiet road with the rig
on a roof mount, or a large fan) to check twist and power.

### 9.4 Endurance and gear life

* 30-60 min of cumulative 5 Hz running in 5-min runs; inspect the stage-1
  gear teeth after each run. Replace printed gears with POM before any
  flight (DESIGN.md 13.3).

## 10. Balancing to the CG

The design CG is 3.1 mm ahead of and 4.4 mm above the simulator model's
centre of mass. On the real bird, measure from the **flap hinge line**
(the centres of the front hinge stubs):

* Target (with the recommended model.yaml change, DESIGN.md 12): the CG
  **27 mm behind the hinge line**, +/-3 mm. To match the current
  model.yaml exactly (30 mm), add about 8 g at the tail carriage.
* Trim with the battery: it slides +/-15 mm on its tray, which moves the CG
  by +/-1.2 mm (38 g x 15 mm / 473 g). Beyond that, ballast.
* Lateral: wings level on the balance jig with the wings at phi = 0 (Hall
  position, glide lock in); add tape weight to the light tip if needed.
* Weigh the finished bird: write the mass into your notes and compare with
  the 473 g budget; every 10 g over costs ~2 % endurance.

## 11. First-flight checklist

Only after sections 9 and 10 are complete and the firmware (CONTROL.md;
none exists today) passes its own bench tests.

1. Battery fully charged, strapped, CG checked with this battery.
2. Gear teeth inspected, grub screws marked and unmoved, no play in the
   yoke bearings, conrod pins retained.
3. All blades seated, twist stops present, no torn film; fold cable taut at
   the open position.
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
   stubs, the conrod eyes and the spar sockets.
10. Wind under 3 m/s for the first flights; no people within 30 m.
