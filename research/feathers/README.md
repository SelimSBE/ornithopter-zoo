# Feathers: which mechanisms actually matter

Distilled from the project's feather-evidence study ("Is there a real
edge for feathers?"). Context: our aircraft class is about 0.8 kg, 1 m
span, 10 m/s cruise, Reynolds number 60-100k.

## The evidence map

| # | Mechanism | Evidence strength | Size of effect found | Applies to us? | Needs separate feathers? |
|---|---|---|---|---|---|
| 1 | **Morphing** (area, sweep, finger spread) | **strong** | Min speed about 7.6 -> 4 m/s tucked -> extended (LisHawk [SS]); PigeonBot turns with finger movement alone [SS] | **partly**: shown on gliders, not flappers; needs actuators + mass | **yes** - overlapping sliding blades are what make it possible |
| 2 | **Slotted wing tip** | **strong** | Hawk gliding with slots: 70-90 % of the drag of the clipped hawk, 7-15 m/s [SS Tucker]; feather tip L/D 4.9 -> 10.1 as base-wing angle rose [SS]. Jackdaw: span efficiency 99.5-107 % of an ideal planar wing gliding at 8.5 m/s; multi-core tip vortex present when flapping too [S] | **partly**: strongest in glide/soaring; our tip blades overlap, not slotted | no - any wing can carry separate tip blades; a hybrid does this |
| 3 | **Upstroke opening** (air passes between feathers) | weak-moderate | Same-skeleton bench test: feathered wing gave more lift and less power than membrane, similar thrust; hover only, numbers in figures [S Yang & Song]. Birds open primaries mainly in slow flight and take-off [SS] | **partly**: matters most at low speed and launch, less at 10 m/s cruise | **yes** |
| 4 | **Directional fastening** between neighbours | moderate | Hooks lock neighbours one way; without them gaps open, especially in turbulence (PigeonBot) [SS]; force values not obtained | **partly** - but it solves a problem only feathered wings have: brings them level with a membrane, not ahead | yes |
| 5 | **Asymmetric vane, per-feather twist** | moderate | Slotting lets each tip feather twist on its own instead of bending the whole wing [S] | yes - our spring tip already does this | no - a battened membrane also twists |
| 6 | **Surface roughness** | moderate | Swift wings: rough and smooth models glide about equally; roughness removes open separation bubbles [SS]. Pigeon-wing models at Re 60-100k: sandpaper turbulators gave more lift and less drag [SS] | partly: our Re is in that range | **no** - a trip strip or texture on film does the same |
| 7 | Damage tolerance and repair | weak | Barbs unzip and re-zip [SS]; one blade can be replaced [J] | yes | yes |
| 8 | Vane permeability | weak | Flight feathers pass a little air; small species differences [SS]; no aerodynamic benefit found | no | - |
| 9 | Silent flight (owl velvet, serrations) | moderate (owls) | Velvet: about 10 dB on an airfoil over a band; leading-edge serrations about 3 dB, high angle only [SS] | no (not a goal) | - |

## The verdicts (from the study)

- **On flapping efficiency at cruise there is no strong evidence of a
  feather edge.** The only direct comparison (one hover bench test) points
  to feathers; everything else that helps (roughness, twist) a membrane
  can copy. [J]
- **There is real evidence of an edge in two places:** the slotted tip,
  and the ability to change shape (morphing, finger control). Upstroke
  opening at low speed and launch is plausible but weakly measured.
- The slotted tip does **not** need a fully feathered wing. Morphing
  **does** need overlapping separate surfaces.
- Feathers' advantages lie in **glide, slow flight and control
  authority**, not plain cruise efficiency.
- **"Slippery polymer" is not quite the issue.** PET on PET has static
  friction 0.31-0.40 (datasheets [SS]) - ordinary, not slippery. What
  film lacks is the feathers' **one-way mechanical interlock**: a
  geometric feature, imitable with texture.
- **"Birds outclass drones" is mostly not about feathers** [J]: muscle
  power density, active control of every joint, dense sensing, a
  shape-changing skeleton, real-time neural control. Feathers are the
  surface that makes skeletal morphing usable.

## Feather anatomy facts worth designing against

- **A real feather vane is not a stiff panel** [C/J]: its estimated
  stiffness is enough only at bird-like widths (half-width ~12 mm).
  Feathers work because they are **narrow and heavily overlapped** - the
  stiff rachis carries the load, each free edge rests on a neighbour.
  Our wide unsupported vanes ask 10-100x more stiffness than a feather
  vane has. **To copy the bird, copy the layout, not the vane material.**
- **Asymmetric vane**: narrow leading side, wide trailing side, so air
  load twists the feather nose-down by itself [SS]. We copy this with an
  offset pivot + spring.
- **Rachis**: tapered beam, section changes round -> rectangular along
  the shaft; bending stiffness depends mainly on the cross-section shape,
  not the keratin; cortex modulus about 2.5 GPa [SS].
- **Slots let each tip feather twist individually** - propeller-style
  washout without bending the whole wing [S jackdaw paper].
- **Feather counts** [S featherbase.info]: carrion crow 10 primaries +
  9-10 secondaries per wing (span ~1.0 m); rock pigeon 10 + 14; most
  passerines 10 primaries. Our wing has **8 blades**, a number that came
  from the simulator's strips, not from a bird or an optimisation.

## Real feathers as a build surface

- Robots that used them: PigeonBot (real pigeon feathers on elastic
  links [SS]); Yang & Song (market goose feathers, hand-picked pairs
  [S]); WindRider (craft feathers glued on foam; glue amount critical,
  flight time fell from 168 s to 64 s [S]). EPFL rejected real feathers
  as too variable [S].
- For: the only surface with one-way interlock and graded stiffness
  built in; cheap; light (pigeon primary ~0.3-0.5 g [E]).
- Against: variability, wear, moisture; needs narrow-blade geometry
  (more blades = more hardware mass); no engineering data.
- Verdict [J]: worth one bench half-wing as a reference; not a
  production surface. Legal: use farm/craft feathers (goose, turkey);
  **do not use wild or protected species**.

## Design takeaways

- The tip is where feather-like design pays: separate, staggered,
  individually twisting tip blades (the slotted-tip effect) - a **hybrid
  layout** (membrane arm + separate tip blades) captures it without a
  fully feathered wing.
- A texture/interlock stand-in (elastic thread, one-way-grip strip along
  the overlap) needs a bench test before it goes in a design.
- Gaps between blades open under load unless neighbours touch AND are
  elastically linked - the difference is larger in turbulence (PigeonBot
  2x2 wind-tunnel evidence, shared by the owner 2026-12-11).
- Owl-style noise features are out of scope; skip.

## Open questions (unknowns flagged in the study)

- Do feathers open on the upstroke at cruise speeds like ours?
- Real feather vane stiffness and areal mass (estimates only).
- Does a slotted tip's glide gain survive flapping at our size?
- Force/interlock numbers of Matloff 2020, Chang 2020, Müller & Patone,
  Tucker, van Bokhorst - paywalled, worth obtaining.

Sources: Tucker 1993/1995 (Harris' hawk slot drag, JEB); KleinHeerenbrink
et al. 2017, J. R. Soc. Interface (jackdaw multi-core tip vortex);
Matloff et al., Science 2020 (directional fastening); Chang et al.,
Science Robotics 2020 (PigeonBot); Ajanic et al., Science Robotics 2020,
arXiv:2002.02421 (LisHawk); Yang & Song 2017, Appl. Bionics Biomech.,
PMC5753016; Di Luca et al. 2017, Interface Focus, PMC5206609.
