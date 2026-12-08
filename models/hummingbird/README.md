# hummingbird

A tailless hover flapper: one wing pair beating fore/aft in a horizontal
stroke plane, steered only by the wingbeat (no tail, no control surfaces).
Copy this folder to start a hover-type model.

![The hummingbird flying the first gates of the agility slalom, 10x slow motion](../../docs/media/hummingbird.gif)

*Agility slalom, 10× slow motion. Drawn as a bionic hummingbird
(`visual: style: bionic_hummingbird`, cosmetic only). Below: a feeding tour in the showcase garden.*

![The hummingbird visiting flowers in a procedural garden](../../docs/media/showcase/hummingbird.gif)

## Inspiration

Hovering hummingbirds and the robots built after them: the AeroVironment Nano
Hummingbird (19 g, 16.5 cm span, ~30 Hz) and the Purdue/KAIST hummingbird
robots. Like those robots, it steers with the left/right stroke amplitude
(roll), the mean stroke angle (pitch) and differential wing pitch (yaw).

## Key numbers

| | |
|---|---|
| mass | 19 g |
| wingspan / wing area | 0.16 m / 59 cm^2 (2 x 7.4 cm x 4 cm, taper 0.8) |
| hover | 32 Hz, stroke amplitude +/-70 deg, mid-stroke angle of attack 30 deg (60 deg at the root, 18 deg at the tip: feather gain 0.5 / 1.2) |
| hover power | 1.21 W (64 W/kg, 64 % of the 1.9 W governor limit), induced power of the 138 cm^2 swept disc included; plain untwisted wings: 72 W/kg |
| limits | f_max 46 Hz, amplitude 80 deg (tip speed 29.9 m/s) |
| hover precision | ~1 mm position error in still air; recovers from 20-45 deg upsets in < 1 s |

## How the controller works

It is a multirotor cascade adapted to a flapper (`controller.py`):

1. **Position**: a PID on position error (plus feed-forward of the reference
   acceleration) gives a desired acceleration, then a desired thrust vector,
   tilt-limited to 70 deg.
2. **Wind feed-forward**: `obs.wind` and a measured drag matrix give the force
   (and hinge moment) the wind causes, which is cancelled before the position
   loop has to see it.
3. **Attitude**: a geometric PD on SO(3), built from `obs.R`, gives body
   torques. The torques are mapped to `stroke_amp_diff`, `stroke_offset` and
   `feather_bias_diff` through control derivatives measured in the wind tunnel.
4. **Thrust and gain scheduling**: thrust goes to stroke amplitude first, then
   to frequency. The torque gains are divided by the current wingbeat "speed"
   (frequency measured from `obs.phase` times amplitude) squared. In vertical
   inflow the wing pitch is raised ("collective pitch") to keep the angle of
   attack.
5. **Modes**: gust holds position; agility flies a half-cosine slalom through
   the gates at 2.8 m/s (3.1 m/s already loses the slalom at the power
   limit); efficiency cruises at 5 m/s along +x; soaring hovers in the updraft and then stops the
   wings flat with opposite twist to autorotate like a maple seed.

## Scores

The current scores are on the [leaderboards](../../leaderboards/README.md), generated from [`results/hummingbird.json`](../../results/hummingbird.json) (recompute with `ornizoo run models/hummingbird --challenge all`). How it flies each challenge:

- **gust**: holds its position over the start point; it fails when strong downdrafts need more thrust than the 100 W/kg power limit allows.
- **soaring**: hovers and climbs 2 m in the updraft on the battery, then, with 30 % of the battery left, stops the wings flat with opposite twist and autorotates like a maple seed. With the downwash modelled (0.2.0) the autorotation sinks at 3.97 m/s in still air (momentum theory ≈ 3.5 m/s; 2.45 m/s before), faster than the 2.5 m/s updraft, so it comes down after about 12 s (score 23.3 -> 2.6 m).
- **agility**: half-cosine slalom through the gates at 2.8 m/s (39 -> 33 gates: hover costs 64 instead of 38 W/kg, so less power is left to manoeuvre).
- **efficiency**: flies straight along +x at 5 m/s (best of 2-6 m/s), where it needs slightly less power than in hover.
- **featherweight**: 19 g; qualifies (survives the calm phase of gust).
