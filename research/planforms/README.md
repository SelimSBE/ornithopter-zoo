# Wing layout: how many blades, how wide, feathered vs membrane

Distilled from the project's blade count/width study and its
membrane-vs-feathered comparison, plus the owner's open questions on
blade shape, overlap and layout.

## Blade counts: birds vs robots vs us

| | Span | Flight feathers / blades per wing | Per metre of semi-span | Source |
|---|---|---|---|---|
| Carrion crow | ~1.0 m | 10 primaries + 9-10 secondaries = 19-20 | ~40 | featherbase.info [S] |
| Rock pigeon | ~0.65 m [E] | 10 + 14 = 24 | ~70 | featherbase.info [S] |
| PigeonBot | pigeon size | ~20 real feathers [E] | - | paywalled [SS] |
| EPFL LisHawk | 1.05 m | 9 artificial (outer morphing part) | - | arXiv 2002.02421 [S] |
| EPFL Di Luca 2017 | small drone | 8 | - | PMC5206609 [S] |
| **Our crow (now)** | 1.0 m | **8** (4 arm + 4 hand) | 16 | project [P] |

The bird has ~2.5x as many flight feathers, and each vane is much
narrower relative to its length (a primary vane is ~0.12-0.15 as wide as
long [E]; our blades are ~0.5). **Our 8 came from the simulator's 8
strips, not from any reasoning about blades.**

## Blade count: what mass says [C]

With span, area and loads fixed, blade hardware (~1 g per extra blade)
trades against surface stiffness (deflection grows as width^4). Lightest
passing surface + hardware, both wings:

| Surface | N=4 | N=6 | N=8 (now) | N=12 | N=20 | Minimum |
|---|---|---|---|---|---|---|
| Plain PET | fails | 273 g | 246 g | 213 g | 220 g | never sensible |
| PET 25 + carbon ribs | **49.4 g** | 52.7 | 57.1 | 66.1 | 84.2 | N=4-5, ~+2.2 g per blade |
| XPS foam | 75.6 | **71.1** | 71.9 | 77.3 | 91.2 | N=6, flat 5-9 |
| PET/XPS/PET sandwich | 65.6 | **63.1** | 65.5 | 72.6 | 89.9 | N=5-6, flat 4-9 |
| Pleated PET | - | 77.3 | 77.0 | 81.2 | 92.7 | flat ~73-77 from 5-10 |

**What the mass curve leaves out** (all favour *more* blades): finer
spanwise twist grading; more upstroke opening between blades (where the
bench evidence found the feathered wing's advantage [S]); damage
tolerance. Inertia and twist frequency are roughly count-neutral [C].

**The simulator cannot judge blade count**: with prescribed twist,
power was the same within 0.1 W from 4 to 16 strips - it measures
numerical resolution, not a blade effect. A real study needs a per-blade
spring-twist model plus a gap/overlap loss model calibrated on the
bench. [C]

## Feathered vs membrane wing

### Measured/calculated comparison [C unless tagged]

| | Membrane wing | Feathered (PET + ribs) | Hybrid: membrane arm + tip blades |
|---|---|---|---|
| Surface + hardware, both wings | **42 g** (21 g wrapped spar) | 73 g | 60 g |
| Parts per wing | ~10 | ~30 + ~45 rib pieces | ~18 |
| Flap inertia (surface parts) | ~1.2e-3 kg m2 | ~2.8e-3 | in between |
| Sim cruise battery power, 10 m/s | 54 W (idealised smooth twist) | 91 W (spring tip as designed) | - |
| Build difficulty | low (~7 steps, hobby-standard) | high (~12 steps, ~90 rib bonds) | medium |

The 37 W gap breaks down as ~34 W **tip-twist model** and only ~3 W
mass [C]. So: *if* a membrane achieved the idealised smooth twist it
would beat the current feathered tip by a wide margin - but most of that
is a twist problem, not a feathers-vs-membrane verdict.

### Field evidence, both directions

- **For feathers**: Yang & Song 2017 [S] - same carbon skeleton, goose
  feathers vs polyester membrane at matched mass; feathered wing gave
  more lift and drew less power (credited to upstroke gaps). One hover
  test, no forward flight.
- **For membrane**: WindRider [S] - flew 168 s on membrane wings, 90 s
  feathered outer, 64 s fully feathered (feathers glued on foam = heavy).
- **No measured propulsive efficiency, cruise power or endurance exists
  for a 0.3-1 kg membrane ornithopter** (looked for, not found).

### Known weaknesses [S/SS]

- Membrane: upstroke drag/negative lift, trailing-edge flutter (large
  drag penalty; scalloped TE helps), tuning-sensitive, poor glide when
  twist is set for flapping. Simulations: softer membrane improves
  efficiency **until it flutters**; moderate camber ~15-20 % best [SS].
- Feathered: many parts, blade-to-blade variability, overlap/seam drag
  (Di Luca [S]), gap control.

### The hybrid argument [J]

Birds are effectively a membrane-like arm (secondaries with closed
coverts) with separate slotted primaries at the hand. A membrane arm
from 0 to ~55 % span + blades 5-8 at the tip is ~13 g lighter than the
full feathered wing, keeps the twisting openable tip (the part both the
bench evidence and the simulator point to), and is the closest to what
the current tools can analyse.

## Blade count and width worth bench-testing (proposal, not a decision)

| Surface | Counts to build | Vane width | Surface spec | Why |
|---|---|---|---|---|
| PET 25 + carbon ribs | **6 and 8** | ~90-112 mm | 1.0-1.2 mm rods @ ~50-60 mm | lightest family at every count; no fewer than 6 until gap/twist effects are tested |
| PET/XPS/PET sandwich | **6 and 9** | ~80-112 mm | core 1.2-2.0 mm | flat minimum 5-9; thinner cores ease the twist-frequency problem |
| Pleated PET | **8-10** | ~75-90 mm | 75 um, ~1 mm pleats | narrower vanes let pleats pass the buckling check |

On mass alone the calculation does **not** favour going towards the
bird's ~20. Arguments for more blades would have to come from
aerodynamics the tools cannot yet see.

## What real feathers have that our blades lack (owner's open questions)

- Asymmetric vanes (narrow leading / wide trailing side) -> self-twist
  the right way.
- Notched tips on outer primaries -> separate "fingers" (slots).
- Tapered, curved shafts -> progressive bend and twist toward the tip.
- Cambered surfaces, not flat film.
- Micro-structure: barbs/barbules that split and re-zip; one-way
  neighbour interlock. Stand-ins to bench-test: elastic thread, one-way
  texture strip, thin ribs copying the barb stiffness pattern.

## Design takeaways

- Do not copy the bird's feather *count* on faith; mass says fewer,
  and the aero arguments for more are unmeasured. Bench-test 6 vs 8.
- The tip is where separation pays: keep (or extend) the separate,
  individually-twisting tip blade group; consider the hybrid.
- Overlap amount is an open question: it must seal when neighbours
  twist differently, and every extra mm is dead mass and friction.
  Current 28.5 mm is from the sim drawing, not an optimisation.
- Any blade-layout change must re-check the blade twist-mode frequency
  against the flap rate (see `../surfaces/`).

Sources: featherbase.info (feather counts); Ajanic et al. 2020,
arXiv:2002.02421 (LisHawk); Di Luca et al. 2017, PMC5206609; Yang & Song
2017, PMC5753016 (the only direct feather-vs-membrane bench comparison);
Zhang et al. 2021, arXiv:2102.12687 (WindRider); Zufferey et al. 2021
(E-Flap).
