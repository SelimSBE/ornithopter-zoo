# dragonfly

A four-winged hover flapper: fore and hind wing pairs beating in a stroke
plane inclined 40 deg to the body, the hind pair a quarter beat ahead of the
fore pair.

![The dragonfly flying the first gates of the agility slalom, 6x slow motion](../../docs/media/dragonfly.gif)

*Agility slalom, 6× slow motion. Drawn as a bionic dragonfly with a
carbon-rod abdomen (`visual: style: bionic_dragonfly`, cosmetic only). Below: patrolling the showcase pond.*

![The dragonfly patrolling over a pond at golden hour](../../docs/media/showcase/dragonfly.gif)

## Inspiration

Dragonflies (Anisoptera) and the Festo BionicOpter (175 g, 63 cm span). The
scale sits between the BionicOpter and insect-sized robots. At 60 g / 36 cm
the zoo's 30 m/s tip-speed rule and the 100 W/kg power limit both leave
margin. Like a real dragonfly, it hovers nose-up (about 18 deg) with the
abdomen hanging, because the inclined stroke plane leans the mean force
forward of the body normal. The 90 deg phase offset between the pairs halves
the wingbeat force ripple.

## Key numbers

| | |
|---|---|
| mass | 60 g |
| wingspan / wing area | 0.364 m / 306 cm^2 (4 wings, 17 cm x 4.5 cm, taper 0.9) |
| hover | 17 Hz, stroke amplitude +/-48 deg, mid-stroke angle of attack 30 deg (feather gain 0.6 root / 1.2 tip), body pitch ~18 deg nose-up |
| hover power | 3.6 W (60 W/kg, 60 % of the 6 W governor limit), induced power of the pairs' shared 0.08 m^2 disc included; untwisted wings: 65 W/kg |
| limits | f_max 29 Hz, amplitude 55 deg (tip speed 29.7 m/s) |
| hover precision | ~1-2 mm position error in still air (1.4 deg pitch ripple); recovers from 20 deg upsets |

## How the controller works

It uses the same cascade as the hummingbird (`controller.py`), with three
differences for the inclined stroke planes:

1. **Tilted thrust axis**: the mean force leans 17.9 deg forward of body z.
   The desired attitude is chosen so this tilted axis, not body z, points
   along the desired force.
2. **Coupled actuators**: left/right amplitude difference both rolls and
   yaws, and so does differential wing pitch. Torques go through the inverse
   of a measured 3x3 control matrix (`stroke_amp_diff`, `stroke_offset`,
   `feather_bias_diff`). Pitch comes from the mean stroke angle
   (`stroke_offset`, common to both pairs).
3. **Coupled drag**: wind feed-forward uses 3x3 drag and air-torque matrices.

Gain scheduling on the measured wingbeat speed is the same as for the
hummingbird. Agility flies a half-cosine slalom at 3.5 m/s (4 m/s misses
gates at the power limit); efficiency cruises at 5 m/s along +x. Soaring ends
with autorotation: the wings stop, creep to a common phase, then lock flat
with opposite twist.

## Scores

The current scores are on the [leaderboards](../../leaderboards/README.md), generated from [`results/dragonfly.json`](../../results/dragonfly.json) (recompute with `ornizoo run models/dragonfly --challenge all`). How it flies each challenge:

- **gust**: holds its position over the start point; it fails when strong downdrafts need more thrust than the 100 W/kg power limit allows.
- **soaring**: hovers in the updraft on the battery, then, with 30 % of the battery left, stops and parks the wings, sets them flat with opposite twist and autorotates. With the downwash modelled (0.2.0) the autorotation sinks at 2.91 m/s in still air (momentum theory ≈ 2.7 m/s; 1.85 m/s before), a little faster than the 2.5 m/s updraft, so it comes down slowly (score 32.5 -> about 7 m).
- **agility**: half-cosine slalom through the gates at 3.5 m/s (21 -> 20 gates).
- **efficiency**: flies straight along +x at 5 m/s, about the fastest it holds altitude reliably.
- **featherweight**: 60 g; qualifies (survives the calm phase of gust).

Known weakness: entering a strong steady updraft (2.5 m/s) from rest causes
a pitch swing of +/-60 deg during the first second before the hover settles.
