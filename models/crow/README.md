# crow

The reference bird-type flapper: wings beat up and down (stroke plane 90 deg)
and a tail steers. Copy this folder to start a forward-flight model.

![The crow in flapping cruise, 3x slow motion](../../docs/media/crow.gif)

*Flapping cruise, 3× slow motion. The crow is drawn as a bionic robot crow:
a graphite shell and wings of separate translucent feather blades with
cyan-blue accent blades (`visual: style: bionic_bird` in its `model.yaml`;
purely cosmetic, the colours are yours to change). Below: the soaring
challenge over the showcase ridge.*

![The bionic robot crow soaring along a ridge in the soaring challenge](../../docs/media/showcase/crow.gif)

## Inspiration

Carrion crow / American crow (*Corvus corone*, *C. brachyrhynchos*): a
generalist flapper of about 400-500 g and 0.9-1.0 m span that cruises at
roughly 9-11 m/s on 4-5 wingbeats per second. One liberty: the model has a
small vertical fin with a rudder (real crows have none), because the
simulated body has no other source of yaw stability.

## Key numbers

| | |
|---|---|
| mass | 0.40 kg |
| wingspan / wing area | 0.95 m / 0.191 m^2 (aspect ratio 4.7) |
| wing loading | 2.09 kg/m^2 (20.5 N/m^2) |
| cruise | 9 m/s, ~4.9 Hz, stroke amplitude +/-35 deg, twist +/-20 deg (0.3x at the root, 1.5x at the tip), hand folded 30 deg at mid-upstroke |
| cruise power | 12.5 W (31 W/kg) at 9 m/s, least 11.8 W at 7-8 m/s; the governor caps it at 40 W |
| power-off glide | min sink 1.64 m/s at 6-7 m/s; best L/D 4.5 at 8-9 m/s (induced drag included) |
| wing | rigid, 3 deg camber, wrist at 45 % of the span (fold up to 60 deg), tail fanning 0.6-1.4x |

The glide ratio is low mostly because the simulator uses a quasi-steady
flat-plate polar, whose 2D lift-to-drag ratio cannot exceed about 6.

## Wing design, measured

Level-flight power at 9 m/s in the wind tunnel (trimmed: drag 0, lift =
weight, no pitch moment), each line adding one feature:

| Wing | Power |
|---|---|
| plain rigid flat wing, twist 15 deg (the 0.1 crow) | 21.5 W |
| + feather gain 0.3 root / 1.5 tip | 14.7 W |
| + 30 deg upstroke fold | 14.0 W |
| + 3 deg camber | 13.3 W |
| + twist 20 deg | 12.5 W |

Tried and rejected: 4 deg washout (+1 %), feather valves (`surface:
feathered`, +15 % at permeability 0.3, +39 % at 0.8: with an actively
twisted wing the valves only cost lift and drag). The tail fan saves 2.6 %
furled at 11 m/s and does little at low speed.

## How the controller works

1. **Guidance** (one method per challenge) turns the task into a desired
   ground velocity. The wind, low-passed over 1 s, is subtracted from it, so
   the bird flies an air-relative speed, course and climb rate.
2. **Energy (TECS-like)**: the wingbeat frequency answers for the total
   energy error (speed + climb), starting from a trimmed frequency table. The
   angle of attack answers for the split between speed and height.
3. **Pitch**: the elevator holds the commanded angle of attack (trim table,
   plus extra lift per g in a turn) with pitch-rate damping. The damping
   leaves out the steady pitch rate of a turn.
4. **Lateral**: course error sets a coordinated bank angle, and differential
   wing incidence (`feather_bias_diff`) holds it. The rudder, then the
   left/right stroke amplitude, kill sideslip and the aileron's adverse yaw.
5. All flapping signals are averaged over one wingbeat. When the battery is
   empty, the bird glides at minimum-sink speed with alpha holding the speed.

## Scores

The current scores are on the [leaderboards](../../leaderboards/README.md), generated from [`results/crow.json`](../../results/crow.json) (recompute with `ornizoo run models/crow --challenge all`). How it flies each challenge:

- **gust**: keeps station on the pace target moving at 9 m/s; it fails by falling behind in strong headwind gusts, when the 40 W power limit leaves no thrust to catch up.
- **soaring**: climbs on the battery first, stops flapping with 2 % left (wings level), then glides at minimum-sink speed along the meandering updraft.
- **agility**: racing line through the inner side of each gate, L1 guidance at 9.5 m/s.
- **efficiency**: level flight along +x at 9.5 m/s, the speed of most metres per joule.
- **featherweight**: 400 g; qualifies (survives the calm phase of gust).
