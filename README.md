# ornithopter-zoo

[![CI](https://github.com/SelimSBE/ornithopter-zoo/actions/workflows/ci.yml/badge.svg)](https://github.com/SelimSBE/ornithopter-zoo/actions/workflows/ci.yml)
[![Website: leaderboards & 3D replays](https://img.shields.io/badge/site-leaderboards_%26_3D_replays-blue)](https://selimsbe.github.io/ornithopter-zoo/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Good first issues](https://img.shields.io/github/issues-raw/SelimSBE/ornithopter-zoo/good%20first%20issue?label=good%20first%20issues)](https://github.com/SelimSBE/ornithopter-zoo/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22)

An open library of ornithopter models: flapping-wing aircraft, from
hummingbird-sized hoverers to crow-sized flappers. Each model is a short YAML
file that describes its body and wings, plus a Python controller that flies it.
Every model flies the same five challenges in the same simulator, so you can
compare designs and control ideas fairly. The aim is a shared, hackable
playground for people curious about flapping flight. You do not need a wind
tunnel or a workshop, only Python.

### Realistic renders (Blender)

![The four starter models in a studio: crow (centre), swift (upper left), dragonfly (right) and hummingbird (lower left), each posed at an instant of its own simulated flight](docs/media/render/studio_group.png)

*Rendered in Blender (Cycles) from real simulated flights. Group shot, **not
to scale**: the smaller models are enlarged to stand beside the crow.*

| ![crow over a meadow](docs/media/render/crow.png) <br> **crow**, banked turn of the agility challenge | ![swift over the hills](docs/media/render/swift.png) <br> **swift**, slalom of the agility challenge |
|---|---|
| ![hummingbird in a garden](docs/media/render/hummingbird.png) <br> **hummingbird**, garden tour | ![dragonfly over a pond](docs/media/render/dragonfly.png) <br> **dragonfly**, pond patrol |

![The four models in flight, rendered in Blender from their simulated trajectories](docs/media/render/hero.gif)

Stroboscopic sequences: [crow banked turn](docs/media/render/crow_sequence.png),
[swift slalom](docs/media/render/swift_sequence.png). Clips:
[crow](docs/media/render/crow.mp4), [swift](docs/media/render/swift.mp4),
[dragonfly](docs/media/render/dragonfly.mp4),
[hummingbird](docs/media/render/hummingbird.mp4) (MP4; GIF and WebP next to
them; [all four](docs/media/render/hero.gif)). How to render them
yourself (Blender 4.2 or newer, CC0 scenery from Poly Haven):
[docs/rendering.md](docs/rendering.md).

### Web page: leaderboards and 3D replays

[![The web page replaying the swift's agility slalom, with live telemetry and the running score](docs/media/website.png)](https://selimsbe.github.io/ornithopter-zoo/)

**[selimsbe.github.io/ornithopter-zoo](https://selimsbe.github.io/ornithopter-zoo/)**
opens on a home page with the rendered clips of the four models, their
numbers and standings, the five challenges and how to contribute. Its
**[leaderboard page](https://selimsbe.github.io/ornithopter-zoo/leaderboard.html)**
shows the leaderboard of every challenge and replays every scored flight in
3D in your browser: the engine's own model geometry and wing motion, slow
motion down to 0.1x, chase, orbit and side cameras, the challenge's gates,
wind and updraft, and the score building up. The page is static (`site/`);
`ornizoo site build` regenerates its data from the simulator and
`ornizoo site serve` shows it locally. See [docs/website.md](docs/website.md).

![The four starter models flying in the showcase scenes: hummingbird (garden tour), dragonfly (pond patrol), crow (soaring challenge) and swift (agility challenge)](docs/media/showcase/hero.gif)

*Real simulated flights replayed in illustrated scenes. A full-resolution
still: [hero.png](docs/media/showcase/hero.png).*

![The four starter models in the engine's own view: hummingbird, dragonfly, crow and swift, in slow motion](docs/media/demo.gif)

## Leaderboards

See **[leaderboards/README.md](leaderboards/README.md)**. The pages are
generated from `results/*.json` and updated automatically after every merge
that changes a model or the engine.

## Wing systems

Since version 0.2.0 a wing is more than a flat plate. In `model.yaml` each
wing pair can choose (all optional; the default is a plain rigid flat wing):

| Option | Keys | What it does |
|---|---|---|
| Surface | `surface: rigid / membrane / feathered`, `camber_deg`, `permeability` | Rigid camber shifts the zero-lift angle; a membrane billows towards whichever side is loaded; feathered wings have valves that open when air presses on the upper surface (less lift lost on the upstroke, at some drag and `CL_max` cost) |
| Twist | `twist_root_deg`, `twist_tip_deg`, `feather_root_gain`, `feather_tip_gain` | Static twist and a spanwise distribution of the commanded feathering |
| Folding hand | `wrist`, `fold_max_deg`, `fold_rate_max_deg_s` | A hand that sweeps back about the wrist, commanded by `fold`, `fold_diff` (roll) and `fold_stroke` (extra fold during the upstroke) |
| Fanning tail | `tail.fan_min`, `tail.fan_max` | Horizontal tail area scaled by the `tail_fan` command |

Nothing is free: every wing motion is paid for in energy and slowed by the
power governor, each mechanism raises the structural mass floor `min_mass`,
and once the soaring battery is empty the fold and feathers only creep.
Measured on the zoo's models: a twisted, folding, cambered crow wing needs
12.5 W instead of 21.5 W in level flight at 9 m/s; spanwise feather twist
cuts hover power from 72 to 64 W/kg (hummingbird) and 65 to 59 W/kg
(dragonfly); the swift's differential fold raises its gust score from 9.01 to
10.41 m/s; feather valves cost power in every configuration tried except an
untwisted wing. Read [docs/wing-design.md](docs/wing-design.md) for the
options, the measurements and recipes, and
[docs/physics.md](docs/physics.md#wing-mechanisms) for the equations.

## Research notes

[research/](research/) distils the project's design research into
referenced tables: which feather mechanisms actually matter
([feathers](research/feathers/)), what to make artificial blade surfaces
from ([surfaces](research/surfaces/)), and how many blades a wing should
have, feathered vs membrane ([planforms](research/planforms/)).

## Quick start

You need Python 3.10 or newer.

```bash
git clone https://github.com/SelimSBE/ornithopter-zoo.git
cd ornithopter-zoo
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e .
```

Watch a model fly in the MuJoCo viewer (this needs a display):

```bash
ornizoo view models/hummingbird                       # free flight
ornizoo view models/hummingbird --challenge agility   # a real challenge episode
```

On macOS, MuJoCo's interactive viewer must be started through `mjpython`,
which comes with the `mujoco` package:
`mjpython -m ornizoo.cli view models/hummingbird`.

Fly all five challenges and print the scores:

```bash
ornizoo run models/hummingbird --challenge all
```

Other commands: `ornizoo fly` prints a text flight log (free flight, or a
challenge episode with `--challenge`), `ornizoo check` validates a model, and
`ornizoo leaderboard` regenerates the leaderboard pages (`--rerun` re-scores
every model first). Run `ornizoo <command> --help` for the options.

## Starter models

| Model | Description |
|---|---|
| [hummingbird](models/hummingbird/) | 19 g, 16 cm tailless hoverer with one wing pair sweeping fore and aft in a horizontal stroke plane. |
| [dragonfly](models/dragonfly/) | 60 g, 36 cm hoverer with two wing pairs (fore and hind) in an inclined stroke plane, inspired by dragonflies. |
| [crow](models/crow/) | 400 g, 0.95 m flapper with one wing pair beating up and down; steers with a tail and fin. Twisted, cambered wings with a folding hand and a fanning tail. |
| [swift](models/swift/) | 45 g, 0.54 m morphing-wing flapper (aspect ratio 12.6) with membrane wings and a folding hand: it rolls with differential fold and can sweep its wings back to glide fast. |

These four models are ranked. [`models/_template`](models/_template/) is a
documented starting point for new models. It is not ranked.

| | |
|---|---|
| ![hummingbird](docs/media/hummingbird.gif) <br> **hummingbird**, agility challenge, 10x slow motion | ![dragonfly](docs/media/dragonfly.gif) <br> **dragonfly**, agility challenge, 7x slow motion |
| ![crow](docs/media/crow.gif) <br> **crow**, free flight, 3x slow motion: the hand tucks on the upstroke | ![swift](docs/media/swift.gif) <br> **swift**, agility challenge, 3x slow motion: the forked tail fans out as commanded |

Showcase renders: [hummingbird](docs/media/showcase/hummingbird.webp) ·
[dragonfly](docs/media/showcase/dragonfly.webp) · [crow](docs/media/showcase/crow.webp) ·
[swift](docs/media/showcase/swift.webp) (GIF and PNG next to them). Every frame is
a real simulated flight; the wings, the folding hands and the tail fan move
exactly as the simulation computes them, and the drawing changes no score.
Reproduce them from the repository root with
`python -m ornizoo.showcase --plain docs/media --gallery docs/media/showcase`.

## The challenges

Every challenge starts the model at 20 m altitude, heading along +x. Full rules:
[docs/challenges.md](docs/challenges.md).

| Challenge | What it measures | Score | Rules |
|---|---|---|---|
| Gust | Holding position (or a steady pace) in turbulence that grows stronger every second | Wind intensity reached before drifting too far, m/s, averaged over 3 seeds. Higher is better. | [gust.py](ornizoo/challenges/gust.py) |
| Soaring | Using a meandering band of rising air with a battery that lasts about one second of full-power flapping | Average altitude over 60 s, m. Higher is better. | [soaring.py](ornizoo/challenges/soaring.py) |
| Agility | Flying a slalom of gates scaled to the model's wingspan | Gates cleared in 20 s. Higher is better. | [agility.py](ornizoo/challenges/agility.py) |
| Efficiency | Covering distance in still air for as little energy as possible | Weight × distance / energy over 60 s (an effective glide ratio; lost height and speed count as energy spent), ending within 3 m of the start altitude. Higher is better. | [efficiency.py](ornizoo/challenges/efficiency.py) |
| Featherweight | Being light while still flying stably | Mass in grams, among models that survive the calm start of the gust challenge. Lower is better. | [featherweight.py](ornizoo/challenges/featherweight.py) |

## How the simulation works

[MuJoCo](https://mujoco.org/) integrates one free rigid body: the fuselage,
which carries all the mass. The wings have no mass and follow the commanded
motion exactly. This keeps the model small and fast, and lets a controller
command wing motion directly instead of motor torques. At every physics step
(1 ms or shorter), each wing is cut into strips. Each strip is treated as a
flat plate in a steady airflow ("quasi-steady blade-element" aerodynamics). The
resulting forces and torques are applied to the body. A horizontal tail, a fin
and fuselage drag are added the same way.

The wings feel their own downwash. A momentum-theory induced velocity, from
the cycle-averaged wing force and the area the wings sweep (the stroke disc
when hovering, the span disc in fast flight), is added to the air every strip
sees. This gives hover its induced power, gliding its induced drag (so aspect
ratio matters) and autorotating wings realistic sink rates; it is checked in
the tests against Prandtl induced drag and actuator-disc hover power.

This is still a deliberately simple model. It leaves out:

- **Unsteady aerodynamics.** There is no leading-edge vortex, rotational lift,
  added mass or wake capture. Lift and drag follow fixed flat-plate curves
  (`CL = CL_max sin 2α`, `CD = CD0 + (CD_max - CD0) sin²α`), and model authors
  set the coefficients.
- **Detailed inflow.** The induced velocity is uniform over the wings
  (no tip vortices, no spanwise or cycle variation), the vortex-ring state
  in steep descent is only approximated, and the tail does not feel the
  wings' downwash.
- **Detailed mechanisms.** Feather valves are lumped per wing, and twist has
  no mass cost. The flat-plate curves cap a wing's 2D lift-to-drag ratio at
  about 6, so glide ratios are lower than real birds'.
- **Spatial wind variation.** The wind is sampled once, at the centre of mass,
  and every wing strip sees that same wind.
- **Wing inertia and flexibility.** Wings are rigid, massless plates, so there
  are no inertial forces, no inertial power and no passive bending or twisting.

Read [docs/physics.md](docs/physics.md) for the equations and a list of what
a higher-fidelity version would add.

## Fairness rules

The engine enforces the same limits on every model. Checks on `model.yaml` run
when the file is loaded, and the power governor runs during flight. The values
come from `ornizoo/spec.py` and `ornizoo/sim.py`.

| Rule | Limit |
|---|---|
| Mass | 0.5 g to 2 kg, fitting in the fuselage at ≤ 2000 kg/m³ |
| Wing loading (mass / total wing area) | at least 0.3 kg/m² |
| Structural mass floor `min_mass` | mass ≥ wing area × 0.30 kg/m² (rigid, membrane) or 0.38 kg/m² (feathered), + 0.5 g and 0.06 kg/m² per folding wing, + 0.2 g per feathered wing, + 0.3 g and 0.3 kg/m² of extra tail area for a fanning tail |
| Wing mechanisms | `|camber_deg|` ≤ 10, `|twist_*_deg|` ≤ 30, feather gains 0–1.5, `wrist` 0.2–0.8 of the span, `fold_max_deg` ≤ 75, `fold_rate_max_deg_s` ≤ 3000, tail `fan_min` ≥ 0.5 and `fan_max` ≤ 2.5 |
| Peak wing-tip speed, `2π · f_max · stroke_amp_max · span`, per wing pair | at most 30 m/s |
| Stroke amplitude limit | at most 80° (other angle limits at most 90°) |
| Wing pairs | 1 or 2 |
| Flat-plate coefficients | `CL_max` ≤ 1.8, `CD_max` ≥ 2.0 and ≥ `CL_max`, `CD0` ≥ 0.03 |
| Fuselage, tail, hinges, timing | `CdA` ≥ 0.1 · π · radius², tail area (fully fanned) ≤ half the wing area, hinges on the fuselage, a declared inertia ≥ half the default estimate, control rate 100–500 Hz, actuator no faster than `1/(2 f_max)` |
| Launch | speed ≤ 1.2 × `cruise_speed` (which must be a speed the model really holds), pitch within ±30° |
| Aerodynamic power | governed to 100 W per kg of model mass: when the filtered power exceeds it, the engine slows every wing motion (wingbeat frequency, stroke amplitude, offset and plane changes, and folding) |
| Soaring battery | 100 J per kg of model mass; when it is empty the wingbeat stops and the wings freeze where they are (feathering and the tail still steer; a hand fold creeps at 20°/s, and feathering of folding wings at 30°/s) |

The full list, with the reason for each rule, is in
[docs/physics.md](docs/physics.md#fairness-rules-on-modelyaml). Every command
is also clipped to the limits the model declares and smoothed by a first-order
filter. Results are deterministic: the same code with the same library
versions gives the same `results/<name>.json`. The official scores are the
ones CI computes on Linux with the versions pinned in
[`constraints-ci.txt`](constraints-ci.txt).

## Add your own model

1. Copy `models/_template` to `models/<your_model>`.
2. Describe your aircraft in `model.yaml`. The template explains every field.
3. Write the controller in `controller.py`.
4. Run `ornizoo check models/<your_model>`, then
   `ornizoo run models/<your_model> --challenge all --json results/<your_model>.json`.
5. Open a pull request. CI re-runs the scores, and the leaderboards update after
   the merge.

[CONTRIBUTING.md](CONTRIBUTING.md) walks through each step, including the sign
conventions that catch most people out.

## Roadmap ideas

None of these exist yet. Discussion and pull requests are welcome.

- A richer inflow model: spanwise and cycle variation of the induced
  velocity, tip losses, and the wings' downwash at the tail.
- Unsteady aerodynamic terms (rotational lift, added mass).
- Wind sampled along the span, so gradients across the wings produce roll.
- Wing mass and inertial power.
- Sensor noise and latency options for more realistic controllers.
- More challenges, such as perching or payload.
- A gallery of rendered flights for every model (the starter models have
  one GIF each in `docs/media/`).

## Licence

MIT, see [LICENSE](LICENSE). By contributing a model you agree to release it
under the same licence. Please read the [code of conduct](CODE_OF_CONDUCT.md).

## Contributors

Thanks to everyone who has flown a bird into the zoo.

<a href="https://github.com/SelimSBE/ornithopter-zoo/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=SelimSBE/ornithopter-zoo" alt="Contributors to ornithopter-zoo" />
</a>

- **[SelimSBE](https://github.com/SelimSBE)** - creator and maintainer

Want your name here? Pick an
[issue](https://github.com/SelimSBE/ornithopter-zoo/issues) and open a pull
request - new models, hardware packages and research are all welcome.
