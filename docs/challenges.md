# Challenges

Five challenges rank the models. This page restates the rules. The official
text is the docstring at the top of each module in
[`ornizoo/challenges/`](../ornizoo/challenges/), and the code there decides
any disagreement.

- [Common rules](#common-rules)
- [Gust](#gust): which model resists wind the most?
- [Soaring](#soaring): which model uses wind currents the most?
- [Agility](#agility): which model is the most agile?
- [Efficiency](#efficiency): which model carries its weight the furthest per joule?
- [Featherweight](#featherweight): which model is the most lightweight?
- [Leaderboard ranking](#leaderboard-ranking)

## Common rules

These are set in `ornizoo/challenges/common.py` and apply to every challenge
that flies:

- The model starts at `(0, 0, 20)` m in the world frame (z up), heading +x, with
  the speed and nose-up pitch from the `launch:` section of its `model.yaml`.
- The controller is created once per episode as `Controller(spec, task)`.
  `task` is a dict whose `"name"` key says which challenge is running.
- `act(obs)` is called at the model's `control_rate`. Before each call the
  challenge fills in `obs.target` and `obs.extra`.
- The episode ends early on a **crash**: the fuselage touches the ground, or the
  state becomes non-finite (MuJoCo reports a numerical blow-up).
- If the controller raises an exception, returns something that is not a
  `Command` (or `None`), or returns a command containing NaN or infinity, the
  episode is aborted. That challenge then scores 0 with an `error` note in the
  results file.
- Everything is deterministic. Gust uses fixed seeds, and the other challenges
  have no randomness.
- `ornizoo fly <model> --challenge <name>` and `ornizoo view <model>
  --challenge <name>` replay a real episode of `gust` (seed 1), `soaring` or
  `agility` or `efficiency`: same task dict, targets, wind and battery as the challenge.
  Without `--challenge` they fly free (empty task dict, no target, still air)
  from the same start point.

The five challenge names, in display order, are `gust`, `soaring`, `agility`,
`efficiency` and `featherweight`.

## Gust

*Which model resists wind the most?* Source:
[`ornizoo/challenges/gust.py`](../ornizoo/challenges/gust.py).

### Rules

- **Pace target.** A target starts at the start position and moves along +x at
  the model's `cruise_speed` (0 for hoverers), at a constant 20 m altitude:
  `target(t) = (cruise_speed * t, 0, 20)`.
- **Wind** (`ornizoo.wind.GustField`). The air is still for the first 5 s.
  After that comes spatially uniform turbulence: a seeded sum of 8 sinusoids
  with frequencies between 0.2 and 3 Hz, random 3D directions and amplitudes
  proportional to `f^(-5/6)`. It is normalised so that its peak magnitude is
  about the intensity

  ```
  I(t) = 0.25 m/s per second * (t - 5 s)      for t > 5 s, else 0
  ```

  The wind does not depend on position.
- **Failure.** The run fails when the distance from the centre of mass to the
  pace target exceeds

  ```
  R = 1.0 m + 2 * wingspan        (wingspan = full tip-to-tip span)
  ```

  It also fails on a crash. The check runs after every control step.
- **Duration.** At most 65 s, at which point I = 15 m/s.
- **Seeds.** Three fixed seeds: 1, 2 and 3.

### What the controller sees

| | Value |
|---|---|
| `task` | `{"name": "gust", "cruise_speed": v, "fail_radius": R, "calm_time": 5.0, "ramp": 0.25}` |
| `obs.target` | current pace-target position, `[cruise_speed * t, 0, 20]` |
| `obs.extra` | `{"target_vel": [cruise_speed, 0, 0]}` |
| `obs.wind` | the local wind, as in every challenge |

### Score

For each seed, the score is the intensity reached at failure, `I(t_fail)` in
m/s, or 15 if the model survives all 65 s. The challenge score is the mean over
the three seeds. **Higher is better.**

The result details also record `qualified`. It is true when the model got past
the calm first 5 s in every seed, and the featherweight challenge uses it. Per
seed, the details give the end time and the reason the run ended: `crash`,
`left radius` or `survived`.

![crow in the gust challenge: top and side views of the three seeds](media/gust.png)

*The crow's three gust runs (`ornizoo run models/crow --challenge gust --plot
docs/media/gust.png`). The grey band spans the fail radius R either side of the pace
target's path.*

## Soaring

*Which model uses wind currents the most?* Source:
[`ornizoo/challenges/soaring.py`](../ornizoo/challenges/soaring.py).

### Rules

- **Battery.** 100 J per kg of model mass. At the 100 W/kg power limit that is
  about one second of full-power flapping. When it is empty, the wingbeat
  stops and every command that moves the wings (stroke amplitude, offset,
  stroke plane and their differentials, the upstroke fold) is frozen at its
  current value, and a hand fold (and the feathering of a folding wing) only
  creeps at 20-30 °/s: no wing motion is free. The controller can
  still steer with the feather angles and the tail (see
  [physics.md](physics.md#battery)). Set the wings up for gliding (stroke
  angle, dihedral, amplitude 0) before the battery runs out.
- **Wind** (`ornizoo.wind.RibbonUpdraft`). A meandering ribbon of rising air
  along +x, and still air everywhere else:

  ```
  centreline  y_c(x) = A * sin(2 pi x / lambda)
  updraft     w(x, y) = peak * exp(-((y - y_c(x)) / width)^2)
  A = 15 m, lambda = 200 m, width = 8 m, peak = 2.5 m/s
  ```

  There is no horizontal wind, and `w` does not depend on altitude or time.
  The start point lies on the centreline.
- **Duration.** 60 s. The episode ends early on a crash.

### What the controller sees

| | Value |
|---|---|
| `task` | `{"name": "soaring", "ridge": {"amplitude": 15.0, "wavelength": 200.0, "width": 8.0, "peak": 2.5}, "battery_J": 100 * mass}` |
| `obs.target` | `None` |
| `obs.extra` | `{}` |
| `obs.wind` | the local wind at the centre of mass |
| `obs.battery_frac` | remaining battery fraction |

The map is public. A controller may rebuild it with
`ornizoo.wind.RibbonUpdraft.from_dict(self.task["ridge"])` and call its
`centreline(x)` and `updraft(x, y)` methods.

### Score

The time-averaged altitude above the ground over the full 60 s, in metres:

```
score = (1 / 60 s) * integral of max(z(t), 0) dt
```

The integral uses the trapezoidal rule over the control steps. Every second
after a crash counts as altitude 0. **Higher is better.** A model that just
falls scores a few metres at most. One that rides the ribbon and climbs scores
more than 20.

The details record whether the model crashed, its maximum and final altitude,
the distance flown along x, the fraction of control steps spent within one
`width` of the centreline, and the energy used.

![crow in the soaring challenge: top and side views](media/soaring.png)

*The crow following the ribbon and climbing
(`ornizoo run models/crow --challenge soaring --plot docs/media/soaring.png`).*

### Hover-type models and the updraft

Since 0.2.0 the wings feel their own downwash (see
[physics.md](physics.md#induced-velocity)). A stopped wing that autorotates
like a maple seed sinks at the momentum-theory rate: 3.97 m/s for the
hummingbird and 2.91 m/s for the dragonfly in still air (1.85-2.45 m/s
before, when the scores of hover-type models were inflated). Both now sink
faster than the 2.5 m/s ribbon rises, so after the battery is empty they come
down; a fixed-wing glider with a low sink rate can stay up and climb.

## Agility

*Which model is the most agile?* Source:
[`ornizoo/challenges/agility.py`](../ornizoo/challenges/agility.py).

### Rules

- Still air. The duration is 20 s, and the episode ends early on a crash.
- **Slalom.** The gates are scaled to the model's full wingspan `b`. Gate
  `i = 1..200` is centred at

  ```
  x_i = 10 b * i
  y_i = +4 b for odd i (the first gate is on the left), -4 b for even i
  z_i = 20 m
  ```

  The gate radius is `r = 1.5 b`.
- **Active gate.** The active gate is the lowest-numbered gate whose plane
  `x = x_i` the model has not crossed yet. When the centre of mass crosses that
  plane moving in +x, the crossing point is found by linear interpolation
  between the control steps on either side of the plane. If that point lies
  within `r` of the gate centre (3D distance), the gate is **cleared**.
  Otherwise it is **missed**. Either way, the next gate becomes active, and
  several gates can be decided in one step. Crossing a plane while moving in -x
  does not count.

### What the controller sees

| | Value |
|---|---|
| `task` | `{"name": "agility", "gate_spacing": 10 b, "gate_offset": 4 b, "gate_radius": 1.5 b, "duration": 20.0}` |
| `obs.target` | centre of the active gate |
| `obs.extra` | `{"gate_index": i, "next_target": centre of gate i+1, "gate_radius": r}` |

### Score

The number of gates cleared in 20 s. **Higher is better.** On the leaderboard,
ties are broken by fewer gates missed. The details list every miss distance.

![hummingbird in the agility challenge: top and side views of the slalom](media/agility.png)

*The hummingbird clearing 33 gates
(`ornizoo run models/hummingbird --challenge agility --plot docs/media/agility.png`).*

## Efficiency

*Which model carries its weight the furthest per joule?* Source:
[`ornizoo/challenges/efficiency.py`](../ornizoo/challenges/efficiency.py).

### Rules

- Still air, no battery limit (the power governor still applies), 60 s, from
  the common start with the model's `launch` speed and pitch.
- Fly anywhere: only the horizontal distance `d` between the start and the
  end point counts, so circling gains nothing.
- The flight must end airborne, with the final altitude within 3 m of the
  start altitude; otherwise the score is 0.
- Task dict: `{"name": "efficiency", "duration": 60, "altitude_tolerance": 3}`;
  `obs.target` is None.

### Score

The inverse cost of transport, a dimensionless effective lift-to-drag ratio:

```
score = m g d / E_eff,   E_eff = E_flap + m g (z_start - z_end) + 1/2 m (|v_start|^2 - |v_end|^2)
```

`E_flap` is the aerodynamic energy the wings used (as counted by the
simulation); lost height and lost speed are charged as energy, gained height
and speed are credited, so gliding down "for free" or diving off the launch
speed is worth nothing: a glider sliding down at constant speed would score
exactly its glide ratio. **Higher is better.** The starter models score
about 0.7-0.8 (hoverers flying forward at 5 m/s) and 2-3 (birds).

## Featherweight

*Which model is the most lightweight?* Source:
[`ornizoo/challenges/featherweight.py`](../ornizoo/challenges/featherweight.py).

### Rules

There is no extra simulation. A model takes part if it is `qualified` in the
gust challenge, meaning it survived the calm first 5 s of every gust seed: it
stayed within the fail radius of its pace target without crashing.

If `ornizoo run` is asked for featherweight without gust, it flies only the
calm 5 s of each gust seed to decide qualification. The result is the same as
from the full gust run, at a fraction of the cost.

### Score

The model's mass in grams. **Lower is better.** Unqualified models are listed
as "not qualified" below the ranking.

## Leaderboard ranking

`ornizoo leaderboard` (in `ornizoo/leaderboard.py`) reads `results/<folder>.json`
for every model folder whose name does not start with `_`. It writes one page
per challenge plus an overview to `leaderboards/`.

- Higher score first, or lower first for featherweight (efficiency: higher first).
- Agility ties are broken by fewer gates missed.
- Any remaining ties are broken by model name.
- A model whose run raised an error is listed with score 0 and the error
  message. In featherweight, errored and unqualified models are listed below
  the ranking.
- In soaring and agility, a model that is not gust-qualified (it could not
  hold its own `cruise_speed` in the calm first 5 s of gust) is marked "NOT
  gust-qualified (cruise/launch speed unverified)": its launch speed, up to
  1.2 × `cruise_speed`, may be free kinetic energy it could not otherwise
  reach.
