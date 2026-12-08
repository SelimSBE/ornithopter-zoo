# Designing wings

Since version 0.2.0 a wing is more than a flat plate with a planform. This
guide is for contributors choosing a wing for a model: what each option does,
what it costs, and what it measurably bought on the zoo's models. The
equations and every coefficient are in [physics.md](physics.md#wing-mechanisms);
the keys and their bounds are documented in
[`models/_template/model.yaml`](../models/_template/model.yaml).

Two rules hold for everything below:

* **Nothing is free.** Every motion of a wing strip is paid for in energy
  and slowed by the power governor, every mechanism adds to the structural
  mass floor `min_mass`, and after the battery is empty the remaining
  mechanisms only creep.
* **Measure before you claim.** Use `wind_tunnel(spec, Command(...),
  airspeed=...)` (it now includes the downwash; `induced=False` for an A/B)
  and fly the challenges. The numbers on this page were measured that way.

## The wing feels its own downwash

The wings now accelerate the air they push on (momentum theory, see
[physics.md](physics.md#induced-velocity)). What that means for design:

| Design choice | Effect through the downwash |
|---|---|
| Larger swept area (span, stroke amplitude) in hover | lower downwash, lower induced power: `P_i = T^1.5 / sqrt(2 rho A)` |
| Larger wingspan in forward flight / gliding | lower induced drag `L^2 / (q pi b^2)`: span, not area, sets it |
| Two wing pairs | they share one disc (the union of the two pairs' discs), so a tandem pair gains less than twice the area |
| Higher mid-stroke angle of attack in hover | the downwash lowers the effective angle; the best hover AoA rose from ~20 to ~30 deg on the starter hoverers |
| Folding the hand | shrinks both the swept area and the span disc |

![Downwash vs momentum theory](media/wing_induced.png)

## Options at a glance

| Option | Keys | Use it for | Cost |
|---|---|---|---|
| Camber (rigid) | `camber_deg` | lift at zero angle of attack on one side: gliding, birds | worse on the reversed stroke; nothing in hover |
| Membrane | `surface: membrane`, `camber_deg` | more lift per degree on both strokes | CD0 + 0.01, the billow lags 2 chords |
| Feather valves | `surface: feathered`, `permeability` | passive unloading of the upstroke when you cannot twist actively | CL_max x (1 - 0.2 p), CD0 + 0.02 p, heavier wing (0.38 kg/m^2) |
| Static twist | `twist_root_deg`, `twist_tip_deg` | trim the spanwise load (washout) | none |
| Spanwise feather gain | `feather_root_gain`, `feather_tip_gain` | match the feathering to the local wing speed | none |
| Folding wrist | `wrist`, `fold_max_deg`, `fold_rate_max_deg_s`; commands `fold`, `fold_diff`, `fold_stroke` | sweep for speed, spread for slow flight, roll, unload the upstroke | 0.5 g + 0.06 kg/m^2 per wing; the fold motion costs energy |
| Fanning tail | `tail.fan_min`, `tail.fan_max`; command `tail_fan` | more tail when slow, less drag when fast | 0.3 g + 0.3 kg/m^2 of extra tail; tail area cap uses `fan_max` |

![Surface types](media/wing_surfaces.png)

The surfaces above, on the 400 g test bird at 12 m/s, wings and body only
(downwash off): camber shifts the zero-lift angle, the membrane steepens
the lift curve symmetrically, feather valves cut the negative lift (the
upstroke side) at a price on the positive side.

## What the mechanisms bought, measured

All A/B numbers are wind-tunnel trims or full challenge runs on the zoo's
models with everything else unchanged.

### Crow (400 g): level-flight power at 9 m/s

| Wing | Power | Change |
|---|---|---|
| plain rigid flat wing, twist 15 deg | 21.5 W | |
| + tip-heavy feather gain (root 0.3, tip 1.5) | 14.7 W | -32 % |
| + hand folded 30 deg at mid-upstroke (wrist 45 %) | 14.0 W | -5 % |
| + 3 deg rigid camber | 13.3 W | -5 % |
| + twist 20 deg (re-optimised) | 12.5 W | -6 % |
| plain wing + 4 deg washout | 21.7 W | +1 % (not used) |
| plain wing + feather valves p = 0.3 / 0.8 | 24.7 / 29.9 W | +15 / +39 % (not used) |
| plain wing, no twist: rigid / valves p = 0.5 | 55 / 52 W (does not trim) | valves help only without active twist |

Feather valves are a passive substitute for active twist: when the
controller twists the wing (`feather_amp`), the valves only cost lift and
drag. The tail fan (0.6x fast, 1.4x slow) saved 2.6 % of the power at
11 m/s and changed glide L/D 3.97 -> 4.09; at 6-7 m/s it is within 0.5 %.

![Swift glide polar and crow power](media/wing_morphing.png)

### Hover models: twisted wings

| Model | Plain | Feather gain root/tip | Hover power |
|---|---|---|---|
| hummingbird (19 g) | 72 W/kg | 0.5 / 1.2 | 64 W/kg (-12 %) |
| dragonfly (60 g) | 65 W/kg | 0.6 / 1.2 | 59 W/kg (-9 %) |

The downwash comes in steeper at the root (where the wing is slow), so the
root wants a larger geometric angle. On the hummingbird a membrane (+3 % at
4 deg of billow, +5 % at 8 deg) and rigid camber (+1 % at 3 deg) cost hover
power: a hover stroke reverses, so a one-sided camber helps
one half-stroke and hurts the other, and the membrane's drag outweighs its
lift.

### Swift (45 g): morphing

See [models/swift/README.md](../models/swift/README.md): sweeping the hands
back cuts the glide sink at 15 m/s from 6.45 to 4.86 m/s (but raises it
below ~12 m/s), and folding one hand to roll lifts its gust score from 9.0
to 10.4 m/s.

## Recipes

* **Hoverer:** big stroke amplitude, a mid-stroke angle of attack around
  30 deg, feather gain ~0.5 at the root and ~1.2 at the tip. Keep the rigid
  flat surface.
* **Flapping bird:** tip-heavy feather gain (root 0.3, tip 1.5), a few
  degrees of rigid camber, an upstroke fold if you have a wrist. Skip valves
  if the controller twists the wing.
* **Glider / soarer:** large span (induced drag), camber, a fanning tail;
  sweep the hands only for fast glides.
* **Agile flyer:** `fold_diff` adds roll authority on top of the aileron
  (differential incidence).

## Pitfalls

* Folding moves the centre of pressure aft: expect a nose-down pitch moment
  and re-trim the elevator (the swift needs ~10 deg more elevator at a 25 deg
  fold).
* `fold_diff` clips each wing to [0, fold_max]: around zero fold only one
  hand moves.
* After the battery is empty a fold or a feather command on a folding wing
  creeps at 20-30 deg/s; set the gliding wing shape while you can still pay
  for it.
* Membrane camber lags the load by about two chord lengths of travel: on a
  fast hover stroke it is never fully developed.
* Every mechanism raises `min_mass`. `ornizoo check` prints the floor if
  the model is too light.
