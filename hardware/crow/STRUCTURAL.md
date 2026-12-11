# Crow: structural integrity and fatigue (predicted)

The crow has not been built. Every number below comes from a hand
calculation. All of them are **predicted**. None has been tested.

The calculation is scripted:

```
python -m hardware.crow.calc.structural          # -> data/structural.json (~10 min)
python -m hardware.crow.calc.structural_figures  # -> img/structural_*.png
```

Files:

- `calc/materials.py` holds every material number and the source it came
  from. Each source is marked as opened or "from memory, not re-checked".
- `calc/structural.py` holds the loads (its own quasi-steady blade-element
  air loads, independent of the simulator), stresses, fatigue, frequencies,
  spar sizing and the before/after comparison.
- `data/structural_before.json` is the same analysis run on the design as
  it was before the rigid-wing change (the 779 g folding-wrist candidate B).
- `tests/test_structural_crow.py` checks that the analysis is internally
  consistent; `tests/test_hardware_crow.py::test_structural_targets_reported`
  checks that every row carries its target and that this document names
  every row below target.

**The air loads must be re-checked after the simulator's aerodynamics
upgrade** (another task is changing the simulator's unsteady model): this
analysis uses its own quasi-steady model and only reads the simulator's
stored cruise cycle as a cross-check (`aero_crosscheck` in the JSON).

## 1. Targets

| what | target | why |
|---|---|---|
| static safety factor, medium/high-confidence data, load in the print layers | **SF >= 1.5** | usual margin for a light aircraft part whose material data are known |
| static SF, low-confidence data (strength from memory, no S-N data) or load **across** print layers | **SF >= 2** | printed interlayer strength scatters widely and PA-CF has no opened data |
| ball bearings | **peak radial load <= C0r / 1.5** (maker's C0r) | oscillating bearings brinell; the pitch bearings barely turn (false brinelling) |
| fatigue life on the usage spectrum (85 % cruise, 12 % at the flap-rate cap, 3 % n = 2.5 pull-ups) | **>= 30 flight hours** | about 200 flights of 8-9 min: a season of test flying for a prototype; a part with a shorter predicted life is an inspection/replacement item, not a design |
| slip clutch (functional, not strength) | slip torque >= 1.25 x flight peak crank torque | it must not slip in a gust, and should slip in a jam |

"SF" below is the static SF over all cases (flapping cases + the one-off
static cases: stall/jam at the current limit, glide lock, 25 g hard
landing). Bearings and the servo/clutch rows have no fatigue life.

## 2. Verdict

This is the **rigid-wing** version (2026-12-10) of candidate B: wing
semi-span 0.50 m, taper 0.8, camber 6 deg, **no wrist and no fold**: a
fixed 11.9 deg bend in a bonded 7075 spar splice at r = 225 mm, the hand
spar ending at r = 350 mm (70 %) in a 7075 spar-end fitting, and blades 6-8
on 2.5 mm carbon quills bonded in that fitting. Flying mass **753.9 g** (747.6 g before the drive fixes;
749.7 g before the body fit fix; folding wrist: 779.0 g), 2308-class motor on 3S with a 22 A limit, gust
case n = 2.5 at the 5.6 Hz cap. The air loads are this module's own
quasi-steady model, trimmed to the real weight.

**Re-run after the body fit fix** (DESIGN.md 8.2; flying mass 747.6 g,
weight 7.33 N): the shell was enlarged, the battery moved from x -90 to
-78, the crank cheeks were drawn at the 17 mm width this analysis already
assumed, and blade 1's film was trimmed clear of the body (its loads here
come from the simulator's strip and did not change); no load path changed.
`data/structural.json` is that re-run. Against the 749.7 g run every safety
factor moved by 0.3 % or less except the keel tube, whose moment aft of the
gearbox fell with the battery's lever arm (SF 1.82 -> 1.90, rows below
updated); still 84 of 92 checks meet their targets and the same 8 miss
(section 3). Where a table here quotes 749.7 g, its numbers differ from the
re-run in the second decimal at most.

**Re-run after the drive collision fix (2026-12-10, flying mass 735.6 g; the later 3.5 g drop to 732.1 g changes no SF by more than rounding; re-run, same 10 misses).**
The fit check found the crank cheeks sweeping through the other wing's
conrod (DESIGN.md 5.2, 8.2). The cheeks are gone: each 5 mm crank pin is
pressed through its gear's 14 mm boss and **overhung** to its conrod, the
output axles end at the gear face, and the conrods are staggered (left rod
mid-plane 3.5 mm in front of the gear face, right rod 10 mm). That moved
load paths, and the drive got worse where the pin force now acts further
out:

| check | before (cheek) | now, left | now, right |
|---|---|---|---|
| crank pin bending, peak stress (stall/jam / gust) | 80 / 80 MPa (simply supported, SF 14.9) | 127 / 127 MPa (SF 9.4, life inf) | 363 / 362 MPa (SF 3.30, life 849 h) |
| crank-pin seat in the gear boss (SF) | 75.0 | 8.6 | 5.7 |
| hub bearing, front: peak load (gust) / SF vs C0r 430 N | 360 N / 0.96 (stall/jam) | 710 N / **0.61** | 953 N / **0.44** |
| hub bearing, rear: peak load (gust) / SF | 112 N / 0.96 (stall/jam) | 238 N / 1.75 | 562 N / **0.77** |
| crank-cheek bearing / cheek lug | 2.62 / 6.57 | removed | removed |
| output axle at the front plate: SF / life (target 1.5 / 30 h) | 1.30 / 22.4 h (44.5 mm axle) | 1.62 / **16.4 h** (32.5 mm) | **1.27 / 6.2 h** |
| conrod big-end net section (eye 20 -> 18 mm) | 13.2 | 9.4 | 9.4 |
| yoke front bearing (SF) | 2.87 | 2.68 (worse side) | |

The hub-bearing loads follow the lever rule: the front F695ZZ (x 37) carries
(x_rod - 27) / 10 of the pin force, 1.55 x on the left and **2.2 x on the
right**, so the right front bearing sees more than twice its static rating
in the gust case and about its rating (406 N) at cruise. Before, the cheek
took part of the pin force and the hub bearing saw about 0.8 x of it. These
bearings missed their target before (0.96); now they miss it by far, and
the right one would brinell in flight, not only at a jam. **This is the
main cost of removing the cheeks and is not solved.** Options, not done
(proposals, not evaluated in the CAD): a larger front hub bearing (6800ZZ,
10 x 19 x 5, C0r 840 N: right front SF ~0.88, still short), or a longer hub
spacing on a wider boss, or a stiffer/larger-bore axle with a hub bearing
on the pin side of the conrod (which is the cheek again, in another form).

Not modelled here: the right yoke's front clevis cheek (moved 6.5 mm
forward with the right conrod) runs into the servo cradle block, and the
servo pocket notches its lower edge by up to about 3 mm of its 14 mm depth
between y 27 and 40 mm (near its root). The yoke "clevis cheeks" row still
assumes the full section; the cradle block round it adds material that is
not counted either.

**Re-run after round 2 of the fit check (2026-12-11, flying mass 753.9 g,
`data/structural.json` is this run).** Three changes moved load paths:

1. *Drive.* The output-gear hubs run on **6800ZZ** (10 x 19 x 5, C0r
   840 N) on a fixed **10 x 6 mm steel axle** instead of F695ZZ on a 5 mm
   axle. The right gear has a forward hub boss reaching x 45.5, past its
   conrod (x 37), carrying a **pair** of 6800ZZ (x 35.5-45.5, 2 x C0r);
   its rear bearing stays at x 25-30, so the pin force now sits between
   the supports. The left gear cannot do the same (its conrod is at x 40,
   one plate thickness from the front plate) and keeps one front bearing
   at x 34-39 and one rear at x 25-30. The axle of the right gear is
   39 mm long (6.5 mm more). Between the plates the 96 T stage-1 gear's
   tips pass 2.5 mm from the left axle's centre line, so the left axle has
   a flat 1.4 mm from its axis over x 11-21 (solid there; found by the fit
   check, DESIGN.md 8.2); it carries 0.87 x the front-plate moment on a
   D-section of Z 41.2 mm^3 (smallest over all directions) instead of
   85.5 mm^3, with Kt 2 for the flat's run-out: a new row.
2. *Wing root.* The spar housing between the two pitch bearings is a cage
   (C-section, 2.1 mm wall, open +/-62 deg at the bottom) for the spar
   horn's swing, and the flap spring is a push-pull cartridge (D 16, 8
   active coils, k_eq 1.87 N m/rad instead of 1.99) with 7075 eye ends,
   a steel tube rod (cross-pinned in the left eye) and a 2.5 mm steel
   inner rod threaded M2.5 into the right eye. New rows below.
3. *The right front clevis-cheek notch* (servo pocket, 2.4 mm deep at
   17 mm from the lever pin, computed from the yoke's drawn servo
   position) is now a row: half the clevis moment on the notched section,
   Kt 2.5.

| check | before (F695ZZ, 5 mm axle) | after, left | after, right |
|---|---|---|---|
| hub bearing, front: peak (gust) / SF vs C0r | 706 / 981 N, **0.61 / 0.44** | 788 N, **1.07** (C0r 840 N) | 743 N, 2.26 (pair, 1680 N) |
| hub bearing, rear: peak / SF | 238 / 560 N, 1.75 / **0.77** | 298 N, 2.82 | 342 N, 2.46 |
| output axle at the front plate: SF / life | 1.63 / **16.7 h** | 10.9 / inf | 8.84 / inf (stall/jam) |
| output axle at the flat by the stage-1 gear (new, left only) | - | 3.02 / inf | |
| gearbox plate, axle bore bearing: CF front / G10 rear | 24.9 / 3.43 (L), 9.25 / 2.80 (R) | 47.7 / 6.60 | 17.8 / 5.39 |
| crank pin bending at the gear face | 9.44 / 3.30 (life 865 h) | 9.14 | 3.20 (life 719 h) |
| conrod-eye F695ZZ (mass up) | 0.96 | 0.93 | |
| flap spring, coil shear | 1.63 | 1.56 (fatigue inf) | |
| spar-housing cage (new) | - | 5.41 (gust) | |
| right front cheek at the notch (new) | - | | 4.80 (stall/jam) |
| flap-spring eye ends / cross pin / inner rod thread / M2.5 in 7075 (new) | - | 22.1 / 6.81 / 25.5 / 13.7 | |

Every other row moved by less than 4 % (mostly the 2.9 % heavier bird).
**The left front hub bearing still misses (1.07 vs 1.5)**: the lever rule
puts (40 - 27.5) / 9 = 1.39 x the left pin force on it. Nothing larger
fits: a bigger bore than 10 mm would cut into the crank pin (its edge is
12 mm from the axle centre) and the left conrod leaves no room in front
of the gear. Options, not done: three 6800ZZ with the front plate 1 mm
further forward (costs clutch space), a needle bearing on the axle (C0r
several kN in the same envelope, but needs a hardened axle as its race),
or an outboard support for the left pin (the cheek again).

**Now: 98 of 104 checks** meet both their SF and life targets (6 miss;
before round 2, 87 of 97 with 10 missing; before the drive collision fix
84 of 92). Earlier text in this section:

**After the drive collision fix: 87 of 97 checks** met both their SF and
life targets (10 missed; before it, 84 of 92, 8 missed). Earlier text,
written for the cheek design:

**Then: 84 of 92 checks** meet both their SF and life targets
(folding-wrist design: 67 of 83). Removing the wrist took 29 g and a
about 30 % of the wing inertia out (mass budget 0.00287 kg m^2 per wing
against 0.00410 before), which lowers every inertia-driven load in the
drive: the gust conrod peak falls from 574 N to
443 N. All the wing-side misses of the folding design
are gone (wrist-socket crushing, outer blade quills, outer clip lives); the
tail blade root (now 5 mm arms), the arm-spar plug end and the slip clutch
now pass. **What still misses** is the drive: the 5 mm-bore F695ZZ
bearings (SF 0.88-0.96 vs 1.5), set by the stall/jam case at the 22 A
current limit, which does not depend on the wing; the gear flanks (Hertz,
judged against yield); the output axle; and the incidence servo.

Peak loads per wing, folding wrist (779 g) against rigid wing (749.7 g):

| case | before: freq (Hz) / conrod (N) / crank torque both (N m) / arm-spar root moment (N m) / hand-spar moment at the wrist (N m) | now: freq / conrod / crank torque / arm-spar root / hand spar at the splice mouth |
|---|---|---|
| cruise | 4.64 / 253 / 2.29 / 4.81 / 1.34 | 4.62 / 186 / 2.34 / 4.00 / 1.01 |
| max_rate | 5.62 / 364 / 3.47 / 6.51 / 1.82 | 5.60 / 262 / 3.56 / 5.21 / 1.29 |
| gust_pullup | 5.62 / 574 / 4.54 / 9.58 / 2.66 | 5.62 / 443 / 3.95 / 8.02 / 2.02 |
| hard landing 25 g (static) | - / 153 / - / 3.04 / 0.63 | - / 114 / - / 2.27 / 0.33 |

(Cruise is trimmed at 10 m/s with 6.4 deg incidence; the gust
case with 17.3 deg for n = 2.5 at the cap. Cross-check against
the simulator's stored cruise cycle (400 g): this model's flap-moment peak
is 2.03 N m per wing against 1.12 N m. The stall/jam case is
3.53 N m at the crank, limited by the ESC current limit, with the
conrod design force 446 N near the dead centre: the same as before.)

## 3. Below target

| part | check | SF / target | life h / target | worst case | data confidence |
|---|---|---|---|---|---|
| F695ZZ yoke bearings | rear bearing radial load vs C0r | 0.88 / 1.5 | - / 30 | stall/jam | high |
| F695ZZ conrod-eye bearings | radial load vs C0r | 0.93 / 1.5 | - / 30 | gust_pullup (stall/jam about the same) | high |
| 6800ZZ output bearings | gear hub L, front: radial load vs C0r (pin overhung 3.5 mm) | 1.07 / 1.5 | - / 30 | gust_pullup | high |
| output gear L 42T m1 (Al 7075-T6) | flank contact with the steel stage-2 pinion (Hertz) | 1.22 / 2 | - / 30 | gust_pullup | low |
| stage-1 gear 96T m0.5 (Al 7075-T6) | flank contact (Hertz, steel pinion on anodised 7075) | 1.40 / 2 | - / 30 | gust_pullup | low |
| incidence servo | torque through the 3:1 link vs 3.5 kg cm | 1.80 / 2 | - / 30 | gust_pullup | low |

(Round 2 of the fit check, 2026-12-11: the output axles and the right
gear's hub bearings now pass, the left front hub bearing does not; section 2.)
What each would take (not done; 1.1 g is left under the 755 g budget cap,
which is a design budget, not a requirement). Text below written before
round 2; the output-gear hub items are superseded by section 2:

- **F695ZZ bearings** (conrod eyes 0.96, output-gear hubs 0.96 / 0.96,
  yoke rear 0.88; stall/jam at the 22 A limit, C0r 430 N): a bearing of
  C0r >= 1.5 / SF x 430 N. F696ZZ (6 mm bore, C0r 670 N) gives 1.50 on the
  conrod and hubs (on the line); F688ZZ (8 mm, 710 N) gives 1.59; the yoke
  rear needs 6800ZZ (10 mm, 840 N: 1.71). Bearing mass alone: 8 x F688ZZ
  (+1.87 g each) and 2 x 6800ZZ (+2.4 g each) = **+19.8 g**, before the
  8-10 mm pins, stubs and axles and the larger eyes and hubs: over the cap.
  Lowering the ESC limit scales the jam loads down, at the cost of the
  gust margin (DESIGN.md 5.5). Until then the bearings are inspection
  items (bench test B5).
- **Output axle** (1.30 vs 1.5, 22 h vs 30 h, stall/jam): a 6 mm axle,
  which needs the 6 mm-bore F696ZZ hub bearings above (+6 g of steel and
  +6.6 g of bearings, *estimate*): +13 g, over the cap.
- **Gear flanks** (output gear L 1.22, stage-1 1.40 vs 2): judged against
  7075 yield because no contact-fatigue data for hard-anodised 7075 were
  found; a wider face or a steel output gear would cost grams not
  available under the cap. Measure them (bench test B6).
- **Incidence servo** (1.80 vs 2 at 3.5 kg cm): a servo of about 3.9 kg cm
  or more (the next class up, a few grams each, *estimate*).

**Jam at speed** is not a design case: the clutch limits the crank torque
to 5.6 N m, 1.6 x the 3.53 N m stall/jam case the parts are checked for.

### 3.1 The 16 misses of the folding-wrist design

| before (779 g) | SF / life h | now |
|---|---|---|
| F695ZZ conrod-eye bearings: radial load vs C0r | 0.75 / - | 0.96 / - (**misses**) |
| hand spar 6x4 CF: hoop crushing at the wrist_hand socket mouth (32 mm socket) | 1.15 / 3.0 | wrist removed: hand-spar crushing at the splice socket 8.55 (meets) |
| F695ZZ yoke bearings: rear bearing radial load vs C0r | 0.77 / - | 0.88 / - (**misses**) |
| output axle 5 mm steel (fixed, 44.5 mm, both plates): bending at the front plate | 1.26 / 4.4 | 1.30 / 22.1 (**misses**) |
| blade clip 8 (PA-CF): tail bending at the ring (Kt 2; 4 x 4 mm) | 3.20 / 15.5 | clip removed: blade 8 is socketed in the spar-end fitting (its socket and bond rows meet, 7.2) |
| F695ZZ output bearings: gear hub, front: radial load vs C0r | 0.92 / - | 0.96 / - (**misses**) |
| blade clip 7 (PA-CF): tail bending at the ring (Kt 2; 4 x 4 mm) | 3.40 / 21.4 | clip removed: blade 7 is socketed in the spar-end fitting (its socket and bond rows meet, 7.2) |
| output gear L 42T m1 (Al 7075-T6): flank contact with the steel stage-2 pinion (Hertz) | 1.14 / - | 1.22 / - (**misses**) |
| F695ZZ output bearings: gear hub, rear: radial load vs C0r | 0.96 / - | 0.96 / - (**misses**) |
| stage-1 slip clutch: must NOT slip in flight: crank torque vs slip torque | 1.23 / - | 1.41 / - (meets) |
| stage-1 gear 96T m0.5 (Al 7075-T6): flank contact (Hertz, steel pinion on anodised 7075) | 1.30 / - | 1.40 / - (**misses**) |
| tail blade root (PA-CF): root arm bending (4 x 1.6 mm); flap-rate ripple 30 % (assumption) | 1.66 / 275 | root arm bending (5 x 1.6 mm); flap-rate ripple 30 % (assumption): 2.07 / 492 (meets) |
| arm spar 10x8 CF: bending at the end of the inner plug (r = 75 mm, Kt 1.3) | 1.40 / 3030 | 1.67 / > 1e5 (meets) |
| blade quill 6 (1.5 mm CF rod, 225 mm blade): root bending where it leaves the clip (vane load at 111 mm) | 1.56 / > 1e5 | 2.5 mm socketed quill: 5.28 / > 1e6 (meets) |
| blade quill 7 (1.5 mm CF rod, 192 mm blade): root bending where it leaves the clip (vane load at 94 mm) | 1.77 / > 1e5 | 2.5 mm socketed quill: 5.00 / > 1e6 (meets) |
| incidence servo: torque through the 3:1 link vs 3.5 kg cm | 1.77 / - | 1.80 / - (**misses**) |

## 4. Before / after, one line per failure mode

`data/structural.json["before_after"]`; SF = static SF over all cases,
life on the spectrum (h). "Before" is the 779 g folding-wrist candidate B
(`data/structural_before.json`); "now" is the rigid wing at 749.7 g. Rows
marked (new) had no counterpart before. `img/structural_margins.png` plots
both.

| failure mode | before SF / life h | now: part | now SF | target | now life h | meets |
|---|---|---|---|---|---|---|
| arm spar at the outer root bearing | 2.23 / > 1e6 | arm spar 10x8 CF | 2.66 | 1.5 | > 1e6 | yes |
| arm spar at the spar horn | 1.61 / 8833 | arm spar 10x8 CF | 1.93 | 1.5 | > 1e5 | yes |
| hand spar at the wrist / splice | 1.60 / 5687 | hand spar 6x4 CF | 2.10 | 1.5 | > 1e6 | yes |
| hand spar hoop crushing | 1.15 / 3.0 | hand spar 6x4 CF | 8.55 | 2 | > 1e6 | yes |
| yoke lever bending | 12.28 / > 1e6 | yoke (Al 7075-T6) | 12.28 | 1.5 | > 1e6 | yes |
| lever-pin seat in the yoke | 21.01 / - | yoke (Al 7075-T6) | 27.07 | 1.5 | - | yes |
| lever pin | 47.33 / inf | lever pin 5 mm steel | 60.98 | 1.5 | inf | yes |
| yoke beam torsion (across layers) | 11.82 / > 1e6 | yoke (Al 7075-T6) | 11.82 | 1.5 | > 1e6 | yes |
| yoke spar housing | 8.42 / > 1e6 | yoke (Al 7075-T6) | 10.10 | 1.5 | > 1e6 | yes |
| spar-bearing pocket ring (across layers) | 6.78 / > 1e6 | yoke (Al 7075-T6) | 8.12 | 1.5 | > 1e6 | yes |
| spar-root bearing vs C0r | 1.89 / - | 6800ZZ spar-root bearings | 2.26 | 1.5 | - | yes |
| yoke bearing rear vs C0r | 0.77 / - | F695ZZ yoke bearings | 0.88 | 1.5 | - | **no** |
| yoke bearing front vs C0r | 2.82 / - | F695ZZ yoke bearings | 2.87 | 1.5 | - | yes |
| conrod shank | 35.02 / > 1e6 | conrod (Al 7075-T6) | 45.12 | 1.5 | > 1e6 | yes |
| conrod eye net section (big end now 18 mm) | 13.16 / > 1e6 | conrod (Al 7075-T6) | 9.40 | 1.5 | > 1e6 | yes |
| conrod buckling | 45.50 / - | conrod (Al 7075-T6) | 58.61 | 1.5 | - | yes |
| conrod-eye bearing vs C0r | 0.75 / - | F695ZZ conrod-eye bearings | 0.96 | 1.5 | - | **no** |
| conrod bearing seat | 27.32 / - | conrod (Al 7075-T6) | 35.19 | 1.5 | - | yes |
| crank pin bending (worst side: right, overhung 10 mm) | 11.60 / inf | crank pin 5 mm steel | 3.30 | 1.5 | 849 | yes |
| crank-pin seat in the output gear (worst side) | 58.23 / - | output gear (Al 7075-T6) | 5.72 | 1.5 | - | yes |
| output-gear bearing vs C0r (worst: right front) | 0.92 / - | F695ZZ output bearings | 0.44 | 1.5 | - | **no** |
| stage-1 gear teeth | 7.97 / > 1e6 | stage-1 gear 96T m0.5 (Al 7075-T6) | 9.14 | 1.5 | > 1e6 | yes |
| stage-1 gear flank | 1.30 / - | stage-1 gear 96T m0.5 (Al 7075-T6) | 1.40 | 2 | - | **no** |
| output gear L teeth | 9.93 / > 1e6 | output gear L 42T m1 (Al 7075-T6) | 11.37 | 1.5 | > 1e6 | yes |
| output gear R teeth | 19.86 / > 1e6 | output gear R 42T m1 (Al 7075-T6) | 22.75 | 1.5 | > 1e6 | yes |
| stage-1 gear on its shaft | 1.23 / - | stage-1 slip clutch | 1.41 | 1.25 | - | yes |
| intermediate shaft torsion | 7.69 / inf | intermediate shaft 5 mm DD steel | 8.80 | 1.5 | inf | yes |
| output axle bending (worst side: right) | 1.26 / 4.4 | output axle 5 mm steel (fixed, 32.5 mm, both plates) | 1.27 | 1.5 | 6.2 | **no** |
| front plate axle bore | 19.38 / - | gearbox front plate (CF 2 mm) | 24.76 | 2 | - | yes |
| rear hinge stub bending | 8.75 / inf | rear hinge stub 5 mm steel | 10.01 | 1.5 | inf | yes |
| rear stub socket | 5.65 / - | stub boss rear (Al 6061-T6) + plate | 6.46 | 2 | - | yes |
| rear stub boss root | 4.00 / > 1e6 | stub boss rear (Al 6061-T6) | 4.57 | 2 | > 1e6 | yes |
| front stub socket | 13.57 / - | stub boss front (Al 6061-T6) + plate | 13.79 | 2 | - | yes |
| wrist_hand socket -> splice hand socket | 3.09 / > 1e5 | spar splice (Al 7075-T6) | 3.08 | 1.5 | > 1e5 | yes |
| wrist_arm socket -> splice arm socket | 7.08 / > 1e6 | spar splice (Al 7075-T6) | 6.11 | 1.5 | > 1e6 | yes |
| blade quill 1 | 3.49 / > 1e6 | blade quill 1 (1.5 mm CF rod, 198 mm blade) | 3.14 | 2 | > 1e6 | yes |
| blade clip 1 | 4.83 / 139 | blade clip 1 (PA-CF) | 4.44 | 2 | 114 | yes |
| twist spring 1 | 6.52 / inf | twist spring 1 (music wire 1.1 mm) | 6.52 | 1.5 | inf | yes |
| blade quill 2 | 3.19 / > 1e6 | blade quill 2 (1.5 mm CF rod, 189 mm blade) | 2.87 | 2 | > 1e6 | yes |
| blade clip 2 | 5.11 / 262 | blade clip 2 (PA-CF) | 4.72 | 2 | 219 | yes |
| twist spring 2 | 5.81 / inf | twist spring 2 (music wire 0.9 mm) | 5.81 | 1.5 | inf | yes |
| blade quill 3 | 3.10 / > 1e6 | blade quill 3 (1.5 mm CF rod, 175 mm blade) | 2.79 | 2 | > 1e6 | yes |
| blade clip 3 | 5.34 / 356 | blade clip 3 (PA-CF) | 4.84 | 2 | 262 | yes |
| twist spring 3 | 6.94 / inf | twist spring 3 (music wire 0.9 mm) | 6.94 | 1.5 | inf | yes |
| blade quill 4 | 3.07 / > 1e6 | blade quill 4 (1.5 mm CF rod, 162 mm blade) | 2.81 | 2 | > 1e6 | yes |
| blade clip 4 | 5.14 / 268 | blade clip 4 (PA-CF) | 4.58 | 2 | 148 | yes |
| twist spring 4 | 5.22 / inf | twist spring 4 (music wire 0.9 mm) | 5.22 | 1.5 | inf | yes |
| blade quill 5 | 2.09 / > 1e6 | blade quill 5 (1.5 mm CF rod, 183 mm blade) | 2.31 | 2 | > 1e6 | yes |
| blade clip 5 | 3.84 / 65.7 | blade clip 5 (PA-CF) | 4.17 | 2 | 54.1 | yes |
| twist spring 5 | 3.26 / inf | twist spring 5 (music wire 0.9 mm) | 3.26 | 1.5 | inf | yes |
| blade quill 6 | 1.56 / > 1e5 | blade quill 6 (2.5 mm CF rod, 182 mm blade, socketed) | 5.28 | 2 | > 1e6 | yes |
| blade quill 7 | 1.77 / > 1e5 | blade quill 7 (2.5 mm CF rod, 180 mm blade, socketed) | 5.00 | 2 | > 1e6 | yes |
| blade quill 8 | 3.21 / > 1e6 | blade quill 8 (2.5 mm CF rod, 157 mm blade, socketed) | 5.72 | 2 | > 1e6 | yes |
| incidence servo | 1.77 / - | incidence servo | 1.80 | 2 | - | **no** |
| spar horn | 8.00 / 555 | spar horn (PA-CF) | 8.14 | 2 | 450 | yes |
| tail blade root | 1.66 / 275 | tail blade root (PA-CF) | 2.07 | 2 | 492 | yes |
| tail quill | 2.68 / > 1e6 | tail quill (1 mm CF) | 2.68 | 2 | > 1e6 | yes |
| elevator servo | 2.06 / - | elevator servo | 2.06 | 2 | - | yes |
| keel tube | 1.82 / - | keel tube 8x6 CF | 1.90 | 1.5 | - | yes |
| glide-lock pin | 8.57 / - | glide-lock pin 2 mm steel | 11.52 | 1.5 | - | yes |
| glide-lock pin seat in the gear | 9.51 / - | output gear L (Al 7075-T6) | 12.78 | 1.5 | - | yes |
| arm spar 10x8 CF: bending at the end of the inner plug (r = 75 mm, Kt 1.3) | 1.40 / 3030 | arm spar 10x8 CF | 1.67 | 1.5 | > 1e5 | yes |
| arm spar 10x8 CF: torsion from the blade pitching moments | 9.97 / > 1e6 | arm spar 10x8 CF | 10.14 | 2 | > 1e6 | yes |
| arm spar 10x8 CF: bending at the splice mouth (r = 194.0 mm, Kt 1.3) (new) | - / - | arm spar 10x8 CF | 3.33 | 1.5 | > 1e6 | yes |
| arm spar 10x8 CF: hoop crushing at the splice socket mouth (31 mm socket) (new) | - / - | arm spar 10x8 CF | 2.15 | 2 | > 1e6 | yes |
| hand spar 6x4 CF: bending at the spar-end fitting mouth (r = 326.0 mm) (new) | - / - | hand spar 6x4 CF | 4.47 | 1.5 | > 1e6 | yes |
| hand spar 6x4 CF: hoop crushing at the spar-end fitting mouth (24 mm socket) (new) | - / - | hand spar 6x4 CF | 9.06 | 2 | > 1e6 | yes |
| arm spar 10x8 CF: bending at the end of the arm end plug (r = 188 mm, Kt 1.3) (new) | - / - | arm spar 10x8 CF | 3.19 | 1.5 | > 1e6 | yes |
| hand spar 6x4 CF: bending at the end of the hand root plug (r = 265 mm, Kt 1.3) (new) | - / - | hand spar 6x4 CF | 1.71 | 1.5 | > 1e5 | yes |
| hand spar 6x4 CF: bending at the end of the hand end plug (r = 320 mm, Kt 1.3) (new) | - / - | hand spar 6x4 CF | 3.17 | 1.5 | > 1e6 | yes |
| hand spar 6x4 CF: torsion outboard of the splice (blade pitching moments) (new) | - / - | hand spar 6x4 CF | 5.12 | 2 | > 1e6 | yes |
| yoke (Al 7075-T6): spring-horn lugs: 3 mm pin bearing, 2 x 3 mm | 32.03 / - | yoke (Al 7075-T6) | 32.03 | 1.5 | - | yes |
| spring-horn pin 3 mm steel: double shear | 57.71 / inf | spring-horn pin 3 mm steel | 57.71 | 1.5 | inf | yes |
| flap spring (music wire 2.5 mm, D 14, 11.25 active): coil shear (Wahl) vs 0.45 Sut; fatigue Zimmerli/Goodman | 1.63 / inf | flap spring (music wire 2.5 mm, D 14, 11.25 active) | 1.63 | 1.5 | inf | yes |
| F695ZZ output bearings: gear hub, front: radial load vs C0r | 0.92 / - | F695ZZ output bearings | 0.96 | 1.5 | - | **no** |
| F695ZZ output bearings: crank cheek: radial load vs C0r | 2.03 / - | (crank cheek removed, 2026-12-10) | - | - | - | - |
| crank cheek (PA-CF): pin-eye net section (lug Kt 3, in-plane) | 5.10 / 81.9 | (crank cheek removed, 2026-12-10) | - | - | - | - |
| output gear L 42T m1 (Al 7075-T6): flank contact with the steel stage-2 pinion (Hertz) | 1.14 / - | output gear L 42T m1 (Al 7075-T6) | 1.22 | 2 | - | **no** |
| output gear R 42T m1 (Al 7075-T6): flank contact at the L-R mesh (Hertz, Al on Al, 1:1) | 2.94 / - | output gear R 42T m1 (Al 7075-T6) | 3.15 | 2 | - | yes |
| gearbox rear plate (G10 2 mm): output-axle bore bearing | 2.65 / - | gearbox rear plate (G10 2 mm) | 3.43 | 2 | - | yes |
| front hinge stub 5 mm steel: bending at the boss face (3.0 mm arm) | 32.17 / inf | front hinge stub 5 mm steel | 32.71 | 1.5 | inf | yes |
| spar splice bond (hand socket, epoxy): shear: torsion + bending couple over 34 mm (judgement) (new) | - / - | spar splice bond (hand socket, epoxy) | 8.44 | 2 | > 1e6 | yes |
| spar splice bond (arm socket, epoxy): shear: torsion + bending couple over 31 mm (judgement) (new) | - / - | spar splice bond (arm socket, epoxy) | 8.19 | 2 | > 1e6 | yes |
| spar-end fitting (Al 7075-T6): spar sleeve bending at its mouth (Kt 2.5) (new) | - / - | spar-end fitting (Al 7075-T6) | 7.71 | 1.5 | > 1e6 | yes |
| spar-end fitting bond (spar, epoxy): shear: torsion + bending couple over 24 mm (judgement) (new) | - / - | spar-end fitting bond (spar, epoxy) | 8.99 | 2 | > 1e6 | yes |
| quill socket 6 (spar-end fitting, epoxy bond): bond shear of the 2.5 mm quill in its 14 mm socket (half the bearing pressure, judgement) (new) | - / - | quill socket 6 (spar-end fitting, epoxy bond) | 4.45 | 2 | > 1e6 | yes |
| quill socket 6 (spar-end fitting, Al 7075-T6): boss wall bending at the mouth (1 mm wall, Kt 2.5) (new) | - / - | quill socket 6 (spar-end fitting, Al 7075-T6) | 5.15 | 1.5 | > 1e6 | yes |
| quill socket 7 (spar-end fitting, epoxy bond): bond shear of the 2.5 mm quill in its 14 mm socket (half the bearing pressure, judgement) (new) | - / - | quill socket 7 (spar-end fitting, epoxy bond) | 4.20 | 2 | > 1e6 | yes |
| quill socket 7 (spar-end fitting, Al 7075-T6): boss wall bending at the mouth (1 mm wall, Kt 2.5) (new) | - / - | quill socket 7 (spar-end fitting, Al 7075-T6) | 4.87 | 1.5 | > 1e6 | yes |
| quill socket 8 (spar-end fitting, epoxy bond): bond shear of the 2.5 mm quill in its 14 mm socket (half the bearing pressure, judgement) (new) | - / - | quill socket 8 (spar-end fitting, epoxy bond) | 4.76 | 2 | > 1e6 | yes |
| quill socket 8 (spar-end fitting, Al 7075-T6): boss wall bending at the mouth (1 mm wall, Kt 2.5) (new) | - / - | quill socket 8 (spar-end fitting, Al 7075-T6) | 5.58 | 1.5 | > 1e6 | yes |
| fin pivot rod 2 mm CF: bending at the carriage bushing (rudder 30 deg) | 17.81 / - | fin pivot rod 2 mm CF | 17.81 | 2 | - | yes |

![margins](img/structural_margins.png)

## 5. What changed, part by part (and why)

Rigid-wing change (2026-12-10), on top of candidate B:

| change | addresses | mass effect (both wings) |
|---|---|---|
| **No wrist, no fold**: wrist_arm, wrist_hand, wrist pins, fold cable, output-gear eccentric pins and bosses, front-plate cable tab removed | owner's decision: rigid wing | -40.0 g |
| **Spar splice** (7075, bonded): fixed 11.9 deg bend, 31 / 34 mm sockets, 8 x 6 and 4 x 2 plugs in the tube ends | keeps the drawn hand sweep without a joint; the plugs stop socket-mouth crushing | +12.7 g (+3.5 g plugs) |
| **Hand spar ends at r = 350 mm** in a 7075 **spar-end fitting** with three 14 mm sockets | the outer 30 % needs no spar | -8.2 g spar, +7.0 g fitting |
| **Blades 6-8 on 2.5 mm quills bonded in the fitting** (no clip, no spring) | quills 6-7 missed SF 2 and clips 7-8 missed 30 h in the folding design | +8.0 g quills, -3.4 g clips, -4.4 g springs, -2.8 g 1.5 mm quills |
| **One hand panel** to r = 368 mm, no tip panel; longer covert film across the bend | no gap at the old wrist station | -3.6 g |
| **Tail blade root arms 4 -> 5 mm** | SF 1.66 < 2 | +0.2 g |
| **Equal strips** (8 x 62.5 mm): the wing does not fold, as `ornizoo.kinematics` lays out a non-folding wing | consistency with the simulator | 0 |

Mass: 779.0 g -> **749.7 g** (DESIGN.md 10). The candidate-B and earlier
changes (7075 yoke, gears and conrod, 10 x 8 arm spar on 6800ZZ, 3S drive,
flap spring, 5.6 Hz cap, clutch) are all kept.

## 6. Method and assumptions

### 6.1 Geometry and mass

Geometry comes from `cad/params.py`, `cad/geom.py` and the CAD part
scripts, read only. The wing is modelled as mass lumps built from the same
items as `calc/massbudget.py`: spar tubes and plugs in segments; blades,
quills and springs at their clips or sockets; leading-edge panels in
segments; splice, spar-end fitting, yoke and incidence servo. Lump inertia
is 0.00297 kg m^2 against 0.00287 in the mass budget
(+3 %; tested within 5 %), plus 0.00173 of added air.

### 6.2 Aerodynamics

An independent quasi-steady blade-element model with 8 equal strips (one
per blade): lift slope 2 pi AR/(AR+2); normal force a sin(a) cos(a) +
1.8 sin(a)|sin(a)|, capped at +/-1.6; the simulator's prescribed feathering
(20 deg x gain, tanh flip); **no fold**; centre of pressure at
0.25 + 0.2|sin(a)| of chord behind a spar at 12 % chord; flat-plate added
mass. Loads act at each blade film's centroid station on the spar (blades
6-8: through their quills into the spar-end fitting). The rigging incidence
is trimmed so the mean lift equals n W: 6.4 deg in cruise,
17.3 deg for n = 2.5.

The simulator was **not** run; its stored cruise cycle is read as a
cross-check only:

| quantity | this model | simulator (stored, 400 g, folding) |
|---|---|---|
| cruise flap moment, peak / minimum | 2.03 / -0.27 N m | 1.12 / -0.10 N m |
| blade pitch moment peaks, blades 1-8 | 0.025-0.049 N m | 0.010-0.032 N m |

### 6.3 Crank dynamics

The crank speed is not assumed constant: one degree of freedom, the crank
angle, J(theta) theta'' = Q - 1/2 J' theta'^2, integrated (RK4) to a periodic
solution; motor DC model, ESC current limit 22 A, the F1 flap spring, gear
efficiency 0.95 per stage. The supply voltage is solved to give the case's
flap rate. Tests: virtual work (crank torque from the rod force equals
2 M_drive g) and the Fourier kinematics against `calc/linkage.py`.

### 6.4 Load cases

| case | flap rate | supply | conrod force (N) | crank torque, both wings (N m) | motor current (A) |
|---|---|---|---|---|---|
| cruise | 4.62 Hz | 6.03 V | -98 / +186 | -1.48 / +2.34 | -2.1 / +11.5 |
| max_rate | 5.60 Hz | 7.79 V | -187 / +262 | -1.83 / +3.56 | -0.3 / +16.9 |
| gust_pullup | 5.62 Hz | 7.71 V | -56 / +443 | -3.60 / +3.95 | -7.3 / +19.8 |

One-off cases: **stall or jam** at the 22 A limit (3.53 N m at the crank;
conrod 251 N at mid-stroke, 446 N 5 deg from the bottom dead centre (design value),
609 N 5 deg from the top); **jam at speed** (cut to the 5.6 N m clutch slip
torque); **glide lock** with loaded wings; **hard landing 25 g** and **hand
catch 10 g** with the wings parked:

| quantity | 25 g landing | 10 g catch |
|---|---|---|
| arm-spar root moment | 2.27 N m | 0.91 N m |
| hand-spar moment at the splice mouth | 0.33 N m | 0.13 N m |
| moment at the spar-end fitting | 0.12 N m | 0.05 N m |
| conrod force | 114 N | 46 N |
| keel moment aft of the gearbox | 4.53 N m | 1.81 N m |

Fatigue spectrum (assumption), as a share of flapping time: 85 % cruise,
12 % at the cap, 3 % n = 2.5 pull-ups. The tables also give the cruise-only
life in the JSON.

### 6.5 Where the load comes from (cruise peaks, one effect at a time)

| model | M_drive (N m) | conrod (N) |
|---|---|---|
| aero only, constant speed | 3.04 | 138 |
| + structural inertia | 3.28 | 156 |
| + added mass | 3.68 | 208 |
| + crank-speed ripple (full model) | 3.33 | 187 |

Crank-speed ripple 42 % peak to peak at cruise (spring fitted).

### 6.6 Materials

Every material value is in `calc/materials.py`. The sources are listed
in section 10.

**PETG**

- In-plane static strength: 31.3 MPa (amza2021, low end).
- Interlayer static strength: 15.3 MPa (amza2021).
- Compressive strength: 41.3 MPa.
- Long-term bearing allowable: 10.3 MPa, taken as 0.25 × compressive
  (judgement).
- Fatigue: a Basquin fit to the martins2024 R = 0.2 data, taken to
  R = −1 with Goodman:
  - in-plane, fully reversed: 2 MPa gives 1.0e6 cycles (≈55 h at
    5.1 Hz); 5 MPa gives 1.2e5;
  - interlayer: strength scaled by 0.49;
  - above 2e5 cycles there is no test data, so this is an extrapolation.

**Carbon tube**

- Flexural strength: 250 MPa design value, from the low end of the
  vendor TDS excerpt.
- Fatigue: S/Su = 1 − 0.0714 log N (from memory).

**POM gears**

- Tooth root: 35 MPa at 1e6 and 22 MPa at 1e8 cycles, × 0.75 at 60 °C,
  × 0.7 when both flanks are loaded (from memory).

**Steel and music wire**

- Shigley endurance limit, with fretting at press fits taken as ÷2.
- Zimmerli spring data (from memory).
- ASTM A228 tensile values (excerpt).

**Bearings**

- MR85: C0r 131 N (maker's page).
- MR128: C0r 218 N (distributor data).
- 683: C0r 180 N (from memory).

**Stress concentrations** (Peterson, from memory)

| feature | Kt |
|---|---|
| lug | 3 |
| socket root | 2.5 |
| cross hole | 2.75 |
| fillet | 1.5-2 |

**Print layer direction** is taken from the CAD print orientation:

- Yoke: printed with the flap axis vertical. Beam torsion and the
  MR128-pocket hoop stress are therefore interlayer.
- Gearbox front-plate bosses: their root bending runs across the layers.
- Clips and the tail blade roots: printed flat, so in-plane.

## 7. New checks of the rigid wing

### 7.1 Spar splice and spar ends

| check | SF / target | life h | case |
|---|---|---|---|
| arm spar 10x8 CF: bending at the outer 6800ZZ (r = 34.0 mm; 8x6 plug inside) | 2.66 / 1.5 | > 1e6 | gust_pullup |
| arm spar 10x8 CF: bending at the end of the inner plug (r = 75 mm, Kt 1.3) | 1.67 / 1.5 | > 1e5 | gust_pullup |
| hand spar 6x4 CF: bending at the splice mouth (r = 259.0 mm) | 2.10 / 1.5 | > 1e6 | gust_pullup |
| hand spar 6x4 CF: hoop crushing at the splice socket mouth (34 mm socket) | 8.55 / 2 | > 1e6 | gust_pullup |
| arm spar 10x8 CF: bending at the splice mouth (r = 194.0 mm, Kt 1.3) | 3.33 / 1.5 | > 1e6 | gust_pullup |
| arm spar 10x8 CF: hoop crushing at the splice socket mouth (31 mm socket) | 2.15 / 2 | > 1e6 | gust_pullup |
| hand spar 6x4 CF: bending at the spar-end fitting mouth (r = 326.0 mm) | 4.47 / 1.5 | > 1e6 | gust_pullup |
| hand spar 6x4 CF: hoop crushing at the spar-end fitting mouth (24 mm socket) | 9.06 / 2 | > 1e6 | gust_pullup |
| arm spar 10x8 CF: bending at the end of the arm end plug (r = 188 mm, Kt 1.3) | 3.19 / 1.5 | > 1e6 | gust_pullup |
| hand spar 6x4 CF: bending at the end of the hand root plug (r = 265 mm, Kt 1.3) | 1.71 / 1.5 | > 1e5 | gust_pullup |
| hand spar 6x4 CF: bending at the end of the hand end plug (r = 320 mm, Kt 1.3) | 3.17 / 1.5 | > 1e6 | gust_pullup |
| hand spar 6x4 CF: torsion outboard of the splice (blade pitching moments) | 5.12 / 2 | > 1e6 | gust_pullup |
| spar splice (Al 7075-T6): hand socket bending at its root by the vertex (Kt 2.5) | 3.08 / 1.5 | > 1e5 | gust_pullup |
| spar splice (Al 7075-T6): arm socket bending at its root by the vertex (Kt 2.5) | 6.11 / 1.5 | > 1e6 | gust_pullup |
| spar splice bond (hand socket, epoxy): shear: torsion + bending couple over 34 mm (judgement) | 8.44 / 2 | > 1e6 | gust_pullup |
| spar splice bond (arm socket, epoxy): shear: torsion + bending couple over 31 mm (judgement) | 8.19 / 2 | > 1e6 | gust_pullup |
| spar-end fitting (Al 7075-T6): spar sleeve bending at its mouth (Kt 2.5) | 7.71 / 1.5 | > 1e6 | gust_pullup |
| spar-end fitting bond (spar, epoxy): shear: torsion + bending couple over 24 mm (judgement) | 8.99 / 2 | > 1e6 | gust_pullup |

### 7.2 Quills of blades 6-8 and their sockets

| check | SF / target | life h | case |
|---|---|---|---|
| blade quill 6 (2.5 mm CF rod, 182 mm blade, socketed): root bending at the socket mouth (vane load at 101 mm; air + inertia, Kt 1.3) | 5.28 / 2 | > 1e6 | gust_pullup |
| quill socket 6 (spar-end fitting, epoxy bond): bond shear of the 2.5 mm quill in its 14 mm socket (half the bearing pressure, judgement) | 4.45 / 2 | > 1e6 | gust_pullup |
| quill socket 6 (spar-end fitting, Al 7075-T6): boss wall bending at the mouth (1 mm wall, Kt 2.5) | 5.15 / 1.5 | > 1e6 | gust_pullup |
| blade quill 7 (2.5 mm CF rod, 180 mm blade, socketed): root bending at the socket mouth (vane load at 100 mm; air + inertia, Kt 1.3) | 5.00 / 2 | > 1e6 | gust_pullup |
| quill socket 7 (spar-end fitting, epoxy bond): bond shear of the 2.5 mm quill in its 14 mm socket (half the bearing pressure, judgement) | 4.20 / 2 | > 1e6 | gust_pullup |
| quill socket 7 (spar-end fitting, Al 7075-T6): boss wall bending at the mouth (1 mm wall, Kt 2.5) | 4.87 / 1.5 | > 1e6 | gust_pullup |
| blade quill 8 (2.5 mm CF rod, 157 mm blade, socketed): root bending at the socket mouth (vane load at 88 mm; air + inertia, Kt 1.3) | 5.72 / 2 | > 1e6 | gust_pullup |
| quill socket 8 (spar-end fitting, epoxy bond): bond shear of the 2.5 mm quill in its 14 mm socket (half the bearing pressure, judgement) | 4.76 / 2 | > 1e6 | gust_pullup |
| quill socket 8 (spar-end fitting, Al 7075-T6): boss wall bending at the mouth (1 mm wall, Kt 2.5) | 5.58 / 1.5 | > 1e6 | gust_pullup |

### 7.3 Outer-panel twist: how the incidence reaches the tip

`calc/structural.py: outer_twist` (`data/structural.json["outer_twist"]`).

* **Incidence**: the servo rotates the whole spar; blades 6-8 follow by
  rigid rotation of the fitting, transfer 0.978 of the servo angle
  (the rest is the spar's elastic wind-up under the blades' own moments).
* **Spar wind-up at the fitting** (torsion of the 10 x 8 and 6 x 4 tubes
  under the blade pitching moments; *estimate*, shear modulus 3.5 GPa):
  4.6 deg in cruise, 7.7 deg at the cap, 10.0 deg in the gust.
* **Passive feathering of blades 6-8**: none in the simulator's sense. Per
  blade, at the cruise peak:

| blade | quill | prescribed feather (gain x 20) | quill deflection at the load | feather from quill bending | nose-up from vane torsion about the quill | net | net in the gust |
|---|---|---|---|---|---|---|---|
| 6 | 2.5 mm, 165 mm free | 22.5 deg | 2.1 mm | 1.6 deg | 3.7 deg | **-2.0 deg** | -4.1 deg |
| 7 | 2.5 mm, 167 mm free | 25.5 deg | 2.1 mm | 1.4 deg | 9.0 deg | **-7.6 deg** | -15.3 deg |
| 8 | 2.5 mm, 150 mm free | 28.5 deg | 1.5 mm | 0.8 deg | 8.8 deg | **-8.0 deg** | -15.5 deg |

The quills hold the blades' incidence in bending (root SF 5.0-5.7) but do
not twist them the way the simulator prescribes: the vane's centre of
pressure lies behind the quill, so the vane rotates nose-up about it. The
outer 30 % of the wing will therefore fly at the servo incidence plus
2-8 deg nose-up in cruise (4-16 deg in the gust), not feathered. This is a departure from the simulated crow
(DESIGN.md 12, row 6), not a strength problem.

## 8. Weak links, ranked

`data/structural.json["ranking"]` ranks every check by its margin against
the target; the eight below target are section 3. The next closest are the
hand spar at its inner plug end (1.71 / 1.5), the arm spar at its root
plug end (1.67 / 1.5), the flap spring (1.63 / 1.5), the slip clutch
(1.41 / 1.25), the elevator servo (2.06 / 2), the tail blade root
(2.07 / 2) and the arm-spar crushing at the splice mouth (2.15 / 2).

## 9. Natural frequencies

Flap rate: 4.62 Hz in cruise, 5.60 Hz at the cap.

| mode | frequency (Hz) | comment |
|---|---|---|
| spar 1st bending (E 28 / 70 / 120 GPa), spar to r = 350 mm | 32.1 / 50.8 / 66.5 | 5.7 x the cap at E 28 |
| spar 2nd bending | 135 / 214 / 280 | clear |
| wing flap on its drive (series: rod, yoke torsion, gears) | 12.3 | 2.2 x the cap (near the 2nd harmonic) |
| blade 1-5 twist on its spring, in air | 5.3-8.7 | at or near 1-2 x the flap rate, as before: the feathering is dynamic |
| blade 6-8 twist about the quill (socket), in air | 49-84 | far above the harmonics: no flutter-like low mode |
| quill bending, blades 1-5, in air | 38-57 | |
| quill bending, blades 6-8 (2.5 mm, socketed), in air | 93-116 | clear |
| keel, cantilevered aft mass (E 28 / 70 / 120) | 51 / 81 / 106 | clear |
| stage-2 / stage-1 gear mesh, cruise | 194 / 1552 | |
| motor rotation, cruise / cap | 129 / 157 | |

Modes within 15 % of a flap harmonic (`near_harmonics`): blade 1 twist (air) 8.7 Hz (cruise, 1.87 x harmonic 2); blade 2 twist (air) 6.2 Hz (max_rate, 1.10 x harmonic 1); blade 3 twist (air) 5.3 Hz (cruise, 1.15 x harmonic 1); blade 3 twist (air) 5.3 Hz (max_rate, 0.95 x harmonic 1); blade 4 twist (air) 5.9 Hz (max_rate, 1.05 x harmonic 1).
These are the spring-mounted blades' twist modes, as in the folding design;
the rigid wing adds no new low mode (the socketed blades and the shorter
spar are stiffer). Flutter in the classical sense (bending-torsion
coupling of the wing) was not analysed; the wing's first bending mode is
32 Hz even at the low modulus and the outer blades' twist modes
are 49 Hz or more.

![frequencies](img/structural_frequencies.png)

## 10. Spar sizing (rigid wing, 749.7 g)

Method: one tube is changed at a time, the other kept as drawn; same load
histories (cruise 10 m/s, gust n = 2.5 at the cap), lump masses rescaled;
frequencies from the FE beam with all lumps (spar to r = 350 mm). Gust SF
on the low-end vendor flexural strength, 250 MPa, bare tube (the check
table counts the plugs). Stations: arm at r = 34 mm, hand at the splice
mouth.

| tube | tubes g/wing | gust SF (250) | cruise life h | tip deflection, cruise, E 70 (mm) | f1 Hz (E 70 / 28) |
|---|---|---|---|---|---|
| arm 6x4 | 8.7 | 0.54 | 0.0 | 30.0 | 23 / 15 |
| arm 7x5 | 9.8 | 0.78 | 30.5 | 18.2 | 30 / 19 |
| arm 8x6 | 10.9 | 1.08 | 9211 | 12.1 | 37 / 23 |
| **arm 10x8 (drawn)** | 13.2 | 1.81 | > 1e6 | 6.5 | 51 / 32 |
| hand 4x2 | 12.0 | 0.73 | 8.8 | 11.1 | 41 / 26 |
| hand 4x3 | 11.2 | 0.54 | 0.0 | 13.2 | 38 / 24 |
| hand 5x3 | 12.6 | 1.32 | > 1e5 | 7.7 | 48 / 30 |
| hand 5x4 | 11.5 | 0.91 | 697 | 8.9 | 45 / 29 |
| **hand 6x4 (drawn)** | 13.2 | 2.10 | > 1e6 | 6.5 | 51 / 32 |

**Answer**: 10 x 8 stays the smallest arm tube that meets 1.5 (8 x 6:
1.08). On the hand, 6 x 4 (2.10) is kept: 5 x 3 reaches only 1.32 at the
splice mouth.

![spars](img/structural_spars.png)

![loads](img/structural_loads.png)
![S-N](img/structural_sn.png)

## 11. Bench test plan

Each pass criterion is tied to a number in this document.

| # | test | set-up | pass criterion |
|---|---|---|---|
| B1 | conrod force in cruise | strain gauge or load cell on the conrod, one wing on the gearbox, 5.1 Hz | peak within ±25 % of the 197 N prediction (75 N with F1). If above 1.25 ×, stop: margins are worse than predicted |
| B2 | crank-speed ripple | encoder or Hall pulses on the output gear, 5.1 Hz | ripple 42 % ± 10 % peak to peak (F1: lower) |
| B3 | spar tube flexural strength | 3-point bend of the 10x8 and 6x4 tubes, 3 samples | ≥ 250 MPa minimum |
| B4 | pin sockets | press each printed socket with its pin, then apply 1e5 cycles at the predicted cruise load (lever 200 N, crank pin 200 N, stub 100 N) | no measurable play (< 0.05 mm) |
| B5 | bearings | run the output gear 1 h at 5.1 Hz | no notchiness when turned by hand afterwards; replace if rough (brinelling is predicted above C0r) |
| B6 | printed-part S-N | 3 coupons per orientation of the actual printer and filament at 5 MPa amplitude | ≥ 1e5 cycles in-plane (prediction 1.2e5) and ≥ 2e4 interlayer. Below that, rescale every PETG life here by the measured ratio |
| B7 | splice and spar-end fitting | bond a test splice and a test fitting on tube offcuts; static moment on the hand spar at the splice up to 1.0 N m (cruise peak), then 2.0 N m (gust), then to failure; the same on a quill in its socket up to 0.3 N m | no bond creep or crack at the gust moment; failure load >= 2 x gust |
| B8 | blade twist mode | pluck test of one blade on its spring (blades 1-5) and of blades 6-8 in their sockets | 5.3-8.7 Hz (springs) and 49-84 Hz (sockets) predicted. If a spring mode is within ±15 % of the flap rate, the feathering will be dynamic: retune the springs |
| B9 | wing flap mode on the drive | tap test with the crank held | ≈ 15 Hz predicted; below 12 Hz means the yoke torsion is softer than assumed |
| B10 | heat | 10 min at cruise on the bench, thermocouple on the motor plate | plate < 50 °C (PETG Tg 73.5 °C) |
| B11 | jam | stall the wing by hand at 2 A, then raise the current limit stepwise | no damage at the planned current limit. Do not jam at speed without a slip clutch (66 N m predicted) |
| B12 | endurance | 30 min run at cruise on the bench | no play growth > 0.1 mm at any joint, no tooth wear marks deeper than 0.1 mm |

## 12. What could not be assessed

- **3D junctions.** The yoke web, the splice and the spar-end fitting and
  the gearbox bosses were hand-bounded with Kt values. There is no FE.
- **Bonded joints.** The splice, fitting and quill-socket bonds use a
  judgement lap-shear allowable from memory; the bond line quality is the
  real unknown (bench test B7).
- **Outer-panel aerodynamics.** The outer blades' loads use the
  simulator's prescribed feathering, which the hardware does not make
  (7.3): their real loads differ.
- **Print quality.** Porosity (12 % in martins2024), interlayer bonding of
  this printer and filament, and moisture were not assessed.
- **PETG fatigue beyond 2e5 cycles**, which is extrapolated. **POM gear
  data and the CFRP S-N curve** are from memory.
- **False brinelling and fretting** of oscillating bearings. Only the
  static C0r was compared.
- **Unsteady aerodynamics.** The quasi-steady model only cross-checks
  against the stored simulator cycle. The simulator's unsteady model is
  being changed by another task and was not used.
- **Dynamic amplification** by modes near the harmonics: blade twist
  near 1 ×, flap mode at 2-3 ×. These modes were not coupled into the
  load histories.
- **Backlash impact loads** from the torque reversal, and the
  rotor-to-wing torsional dynamics beyond one degree of freedom.
- **Crash loads** beyond the assumed 25 g. Ground strike on the tail and
  fin.
- **Temperature.** There is no thermal model; motor temperature is from
  memory.
- **Glide-lock geometry**, which is not in the CAD (assumed).
- **Spar torsion stiffness**: the carbon-tube shear modulus is from memory, so the
  wind-up in 7.3 is an estimate.

## 13. Sources

Opened:

- martins2024: Polymers 16(13):1868, 2024. PETG tensile, S-N at
  R = 0.2, Tg.
- amza2021: Polymers 13(4):562, 2021. PETG horizontal and vertical
  strength, compression.
- easycomp_8x6: a composites vendor's 8 mm pultruded tube product page.
- nsk_mr85: a bearing maker's MR85ZZ catalogue page.
- skd_mr128: distributor page for MR128ZZ.

From a search excerpt only, not opened:

- prusament_petg_secondary (a filament maker's PETG data sheet);
- easycomp_tds_secondary (flexural 250-400 MPa);
- astm_a228_excerpt.

From memory, not re-checked:

- memory_shigley;
- memory_peterson;
- memory_polymer_gears;
- memory_polymers;
- memory_cfrp;
- memory_bearings;
- memory_misc;
- memory_metals (aluminium 6061-T6 and 7075-T6);
- CF_ROD_SHEAR and EPOXY_LAP_SHEAR in `calc/materials.py`.

The full reference text for each source is in `calc/materials.py`
(`SOURCES`).
