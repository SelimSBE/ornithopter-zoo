# Blade / feather surfaces: what to make them from

Distilled from the project's blade-surface study ("What should the
feather blades be made of?"). The question: each wing blade is a carbon
quill with a film vane held along one line - what surface construction
holds its shape under flapping loads, at what mass?

## The load context (crow hardware, [C] from the project's strip loads)

| | blade 3 (inner) | blade 7 (outer) |
|---|---|---|
| cruise mean pressure (4.62 Hz, 10 m/s) | 33 Pa | 49 Pa |
| cruise peak | 75 Pa | 106 Pa |
| worst case (gust pull-up 2.5 g) | 149 Pa | 248 Pa |

Pass criterion used: vane edge deflection <= 5 % of half-width at the
cruise peak, <= 10 % worst case, stresses within limits.

## Headline results

- **Unsupported 25 um film cannot hold its shape** - it bends ~160x its
  half-width at cruise peak; its lowest natural frequency (~2 Hz) is
  *below* the 4.6 Hz flap rate. Thicker plain film does not fix it at
  any sensible mass (190 um still fails, +45 g). [C]
- **Three families pass with modest mass** [C]:
  1. **Film + carbon ribs ("barbs")** - 25 um PET + 0.8 mm carbon rods
     every ~32 mm: passes on all 8 blades, **+5 g** for the aircraft.
     Lightest by far.
  2. **Foam-cored sandwich** (12 um PET / 2 mm XPS / 12 um PET) -
     passes with margin, **+17 g**.
  3. **Pleated film** (75 um PET, 1.5 mm ridges) - stiffest per gram on
     paper but the facet-buckling check is the least certain number;
     needs a bench test first.
- **Kite-style edge threads/frames and arches do not work** on these
  long narrow vanes [C].
- **Twist warning**: added surface mass lowers the blade twist mode.
  Blade 3 twists at 5.3 Hz already (inside the 4.6-5.6 Hz flap range);
  ribs -> ~5.05 Hz, sandwich/foam -> ~4.6 Hz, right on the cruise flap
  rate. May matter more than deflection itself. [C]

## Candidate surfaces, side by side

Deflection is at cruise peak, blade 3 / blade 7, as % of half-width.
All [C] unless tagged.

| Candidate | g/m2 | Added mass (16 blades) | Deflection b3 / b7 | Lowest freq b3/b7 (Hz) | Twist freq b3 (now 5.31) | Holds shape? |
|---|---|---|---|---|---|---|
| PET 25 um (baseline) | 35 | 0 | 16 500 % / 30 000 % (folds) | 2.2 / 1.9 | 5.31 | no |
| PET 190 um | 264 | +44.7 g | 50 % / 111 % | 24 / 21 | 3.88 | no |
| **PET 25 + CF rod 0.8 @ 32.5 mm** | 62 | **+5.3 g** | 3.5 % / 4.7 % | 132 / 161 | 5.05 | **yes (all 8)** |
| PET 25 + CF rod 1.0 @ 52.5 mm | 60 | +4.9 g | 4.2 % / 5.0 % | 91 / 111 | 5.07 | yes, just |
| XPS foam 3 mm | 120 | +16.6 g | 3.0 % / 6.1 % | 121 / 106 | 4.61 | inner only |
| **PET 12 / XPS 2 / PET 12 sandwich** | 123 | **+17.3 g** | 1.2 % / 2.3 % | 194 / 170 | **4.59** | **yes** |
| PET 75 pleated, h 1.5 / pitch 5 | 122 | +16.9 g | 1.3 % / 2.7 % | 182 / 159 | 4.60 | inner only (buckles on outer) |
| Foam 0.4 mm (BionicSwift thickness) | 16 | -3.7 g | 1 100 % / 2 000 % | 9.7 / 8.4 | 5.51 | no |

**Sensitivity** [C]: if the carbon rod is only 40 GPa (one maker's sheet
says 28-40 GPa for pultruded rod; the project uses 110), the lightest
passing rib becomes 1.0 mm @ 30 mm (+8.6 g). **The rod modulus matters
a lot; measure it.** XPS modulus (10-40 MPa range) moves the foam rows;
the sandwich barely changes.

## Artificial-feather material comparison (from edge_REPORT section B)

| Surface | g/m2 | Holds shape at half-width 50 / 25 / 12 mm | Notes |
|---|---|---|---|
| PET 25 um | 35 | no / no / no | baseline |
| PET 125 um | 174 | no / no / yes | |
| **PET 25 + carbon barbs 0.8 @ 32 mm** | 62 | **yes / yes / yes** | lightest, barb-like layout |
| Icarex + carbon rod 0.6 @ 30 (EPFL type) | 55 | no / yes / yes | |
| XPS foam 3 mm | 120 | borderline / yes / yes | |
| **PET 12 / XPS 2 / PET 12** | 123 | **yes / yes / yes** | stiffest, simplest single piece |
| PLA "barbs" 0.4 x 0.8 @ 5 mm printed on PET 25 | 114 | no / **yes / yes** | texture and stiffness gradeable like a real feather |
| Real feather vane (goose/pigeon) | 40-120 [E] | no / borderline / **yes** | the only one with the one-way interlock [SS] |

## What flying robots actually use [S]

| Robot | Mass, span | Construction | Note |
|---|---|---|---|
| Festo BionicSwift | 42 g, 0.68 m | Shingled **0.4 mm foam** lamellae on a carbon quill; open on upstroke, close on downstroke | ~7 min flight |
| EPFL LisHawk | 284 g, 1.05 m | 9 feathers/wing: **0.3 mm glass-fibre skeleton + Icarex**, 1.5 mm carbon tube shaft, elastic pre-tension links | glider with propeller, not a flapper |
| EPFL Di Luca 2017 | small drone | 1.5 mm carbon shaft + 0.2 mm FR4 frame + Icarex | unjoined overlaps added drag |
| WindRider | 667 g, 1.95 m, ~4 Hz | Real craft feathers glued on 3 mm EPP | glue made feathers rigid and heavy; 168 s (membrane) -> 64 s (full feathers) |
| E-Flap | 510 g, 1.5 m, 4-5.6 Hz | Membrane: ripstop nylon 48 g/m2, **1.5 mm carbon chord rods every ~15 cm**, Dyneema camber loop | both wings 82 g, 100+ flights |
| Hobby membrane ornithopters | various | Film or ripstop tensioned on spar + battens | tension comes from the frame, not the film [S ornithopter.org] |

**Nobody uses an unsupported single-quill film vane.** Every working
flapper either tensions the membrane on a frame or gives each feather a
stiff skeleton/core.

## Material data used (with tags)

- PET film: density 1.39 g/cm3 [SS], modulus 3.6-5.1 GPa (4.0 used) [SS]
- Icarex: 37 g/m2 [SS]; stiffness data **not found**
- Ripstop nylon: 48 g/m2 [S E-Flap]
- Carbon rod: E 40/110/140 GPa [P]; one maker's sheet gives 28-40 GPa [SS] - measure before trusting
- XPS: modulus 10-40 MPa (15 used), 40 kg/m3 [SS]; **Depron's own data sheet not found**
- EPP: ~5 MPa at 30 g/l [C/E scaled]; **modulus at 20-30 g/l not found**
- PET-on-PET static friction: 0.31-0.40 [SS datasheets]

## Design takeaways

- Default candidate: **PET 25 um + 0.8-1.0 mm carbon rod ribs** - the
  barb layout, lightest passing, +5 g. Backup: **PET/XPS/PET sandwich**
  (+17 g) if build simplicity wins - but check the twist-frequency drop.
- **Measure the actual carbon rod modulus and foam modulus first** - the
  conclusions are sensitive to both.
- Flutter cannot be ruled out on paper for ribbed film panels
  (115-230 Hz); a fan test is the cheap check.
- Glue mass is the main sandwich uncertainty (~10 g/m2 assumed [E]).

## Bench test proposal (from the study, ~EUR 50-80)

Build full-size blade 7 + blade 3 of: (A) ribbed PET, (B) sandwich,
(C) pleated PET, plus the current film as reference. Static sand-bag
loading to 250 Pa, rod-modulus cantilever test, tap test for natural
frequencies, fan/leaf-blower airflow at ~10 m/s with slow-mo video,
servo flex rig at ~5 Hz for 10^5-10^6 cycles, and weigh everything.

Sources: Festo BionicSwift press material; Ajanic et al. 2020,
arXiv:2002.02421 (LisHawk); Di Luca et al. 2017, PMC5206609; Zhang et al.
2021, arXiv:2102.12687 (WindRider); Zufferey et al. 2021, IEEE RA-L
(E-Flap); ornithopter.org membrane-wing build guide; Yang & Song 2017,
PMC5753016.
