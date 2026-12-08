# Contributing to ornithopter-zoo

Thank you for your interest! The most common contribution is a **new model**: a
folder `models/<name>/` with a `model.yaml` and a `controller.py`. This guide
walks through submitting one. Further down it covers the rules for entries,
how scores are verified, how to propose a new challenge or a physics change,
and how to set up a development environment.

You need Python 3.10 or newer and git. You do not need to know aerodynamics or
MuJoCo beforehand. [docs/physics.md](docs/physics.md) explains the model, and
[docs/challenges.md](docs/challenges.md) explains the challenges.

- [Submitting a model](#submitting-a-model)
  1. [Set up](#1-set-up)
  2. [Copy the template](#2-copy-the-template)
  3. [Describe the aircraft in model.yaml](#3-describe-the-aircraft-in-modelyaml)
  4. [Write the controller](#4-write-the-controller)
  5. [Check the model](#5-check-the-model)
  6. [Watch it fly](#6-watch-it-fly)
  7. [Score it](#7-score-it)
  8. [Preview the leaderboards](#8-preview-the-leaderboards)
  9. [Open the pull request](#9-open-the-pull-request)
- [Rules for entries](#rules-for-entries)
- [How scores are verified](#how-scores-are-verified)
- [Proposing a new challenge or a physics improvement](#proposing-a-new-challenge-or-a-physics-improvement)
- [Development setup and tests](#development-setup-and-tests)
- [Notes for maintainers](#notes-for-maintainers)

## Submitting a model

### 1. Set up

Fork the repository on GitHub, then:

```bash
git clone https://github.com/<your-username>/ornithopter-zoo.git
cd ornithopter-zoo
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[test]"
git checkout -b add-<your_model>
```

### 2. Copy the template

```bash
cp -r models/_template models/<your_model>
```

On Windows PowerShell, use `Copy-Item -Recurse models\_template models\<your_model>`.

Folder names may contain only lowercase letters, digits, `_` and `-`, and must
not start with `_` (names starting with `_` are reserved for the template and
are never ranked). Set `name:` in `model.yaml` to the folder name: the
results file is named after the folder and the leaderboard shows `name:`, so
`ornizoo check` and the model loader reject a ranked model whose `name:`
differs from its folder.

### 3. Describe the aircraft in model.yaml

[`models/_template/model.yaml`](models/_template/model.yaml) has a comment on
every field, including the optional ones and their defaults. Units are SI (m,
kg, s, Hz) and **angles are in degrees**. Unknown keys are rejected, so a typo
gives an error instead of being silently ignored.

The main fields:

| Field | What it is |
|---|---|
| `name`, `author`, `description`, `inspiration` | Who made it and what it is based on. `inspiration` is required for the zoo (see [rules](#rules-for-entries)). |
| `mass` | Total mass in kg, all of it in the fuselage. Must be between 0.5 g and 2 kg. |
| `body` | Fuselage `length` and `radius` (used for ground contact and drawing) and drag area `CdA`. `inertia` is optional and estimated if left out. |
| `aero` | Flat-plate coefficients `CL_max` (≤ 1.8), `CD_max` (≥ 2.0 and ≥ `CL_max`) and `CD0` (≥ 0.03) for every surface. |
| `wings` | A list of 1 or 2 wing pairs. Each pair has the **left** wing's hinge position `root` (y ≥ 0), `span` (one wing, hinge to tip), mean `chord`, `taper` or `planform`, `stroke_plane_deg` (0 = horizontal stroke for hovering, 90 = up-and-down beat as in birds), `feather_neutral_deg`, `flip_sharpness` and `phase_offset_deg`. Optional wing mechanisms: `surface` (`rigid`, `membrane`, `feathered`), `camber_deg`, `permeability`, twist (`twist_root_deg`, `twist_tip_deg`, `feather_root_gain`, `feather_tip_gain`) and a folding wrist (`wrist`, `fold_max_deg`, `fold_rate_max_deg_s`); see [docs/wing-design.md](docs/wing-design.md). |
| `limits` | The largest values the controller may command. `f_max` and `stroke_amp_max_deg` are required. The others have defaults. |
| `defaults` | The command used for every field a controller leaves as `None`. Your model should fly reasonably with these alone. |
| `tail` | Optional horizontal tail and vertical fin (area and distance behind the CoM). Area 0 means no surface. `fan_min`/`fan_max` make the horizontal tail fan (command `tail_fan`). |
| `launch`, `cruise_speed` | Initial horizontal speed (at most 1.2 × `cruise_speed`) and pitch (within ±30°) at the start of every challenge, and the forward speed the gust pace target uses (0 for hoverers). `cruise_speed` must be a speed your model really holds in level flight: a model that cannot keep pace in the calm first 5 s of gust is not gust-qualified, and the soaring and agility leaderboards flag it. |
| `visual` | Optional and purely cosmetic: how the model is drawn (style, colours, proportions, or your own mesh files). See [Give it a look](#give-it-a-look-optional). |

The fairness rules are checked whenever the file is loaded: mass range, a
structural mass floor (wing area × 0.3 kg/m², 0.38 for feathered wings,
plus the mass of each mechanism), bounds on every mechanism parameter, peak tip speed ≤ 30 m/s, stroke amplitude limit ≤ 80°
(other angle limits ≤ 90°), bounds on the aerodynamic coefficients, a
fuselage drag floor (`CdA` ≥ 0.1 · π · radius²) and density (the mass must
fit in the fuselage at ≤ 2000 kg/m³), inertia, hinge position, tail size,
launch speed and controller timing. [docs/physics.md](docs/physics.md#fairness-rules-on-modelyaml)
lists them all with the reason for each. The error message says which rule
failed and by how much. The peak tip speed uses your `limits`,
`2π · f_max · stroke_amp_max · span`, so a long wing needs a lower `f_max` or
a smaller amplitude limit.

### 4. Write the controller

`controller.py` must define a class named `Controller`. The engine creates one
instance per episode with `Controller(spec, task)`. It then calls
`act(obs)` at the model's control rate and applies the returned `Command`
until the next call. Subclassing `BaseController` gives you `self.spec` (the
parsed `ModelSpec`), `self.task` (a dict) and `self.dt` (the control period in
seconds).

```python
from ornizoo.controller import BaseController, Command, Observation


class Controller(BaseController):
    def act(self, obs: Observation) -> Command:
        return Command()          # every field None: fly the model's defaults
```

The instance lives for one episode only, so it can keep state such as
integrators, timers or the altitude it started at.

#### What the controller sees: `Observation`

All values are numpy arrays or floats. World frame: z up. Body frame: x
forward, y left, z up.

| Field | Meaning |
|---|---|
| `t` | simulation time (s) |
| `pos`, `vel` | centre-of-mass position (m) and velocity (m/s), world frame |
| `R` | 3×3 rotation matrix, body to world |
| `quat` | orientation quaternion (w, x, y, z) |
| `euler` | (roll, pitch, yaw) in radians |
| `omega` | angular velocity in the **body** frame (rad/s) |
| `airspeed` | velocity relative to the local air, body frame: `R.T @ (vel - wind)` |
| `wind` | local wind at the centre of mass, world frame |
| `target` | 3-vector set by the challenge (a waypoint or gate), or `None` |
| `battery_frac` | remaining battery fraction (1.0 when there is no battery) |
| `phase` | wingbeat phase in [0, 2π): 0 = stroke at its centre and increasing, π/2 = at its maximum |
| `extra` | dict of challenge-specific information |

`self.task.get("name")` tells you which challenge you are flying (`"gust"`,
`"soaring"`, `"agility"` or `"efficiency"`). What each challenge puts in `task`, `obs.target`
and `obs.extra` is listed in [docs/challenges.md](docs/challenges.md).
`ornizoo fly` and `ornizoo view` without `--challenge` fly free: an **empty**
task dict and no target, so use `self.task.get("name")` (not
`self.task["name"]`) and handle `obs.target is None`. With `--challenge gust`
(or `soaring`, `agility`) they replay the real challenge episode.

**Soaring and the battery.** When the battery is empty, the wingbeat stops
and every command that moves the wings (`stroke_amp`, `stroke_offset`,
`stroke_plane` and their differentials, `fold_stroke`) is frozen at its
current value; the feather fields and the tail still respond, and the fold
(and the feathering of a folding wing) only creeps at 20-30 °/s. Put the wings where you want
them for gliding (amplitude 0, stroke angle, dihedral) while some battery is
left. Also, every wing movement costs energy and counts against the power
governor, not only the wingbeat.

#### What the controller commands: `Command`

Every field is optional. `None` means "use the `defaults:` value". Values are
in **radians** (except `freq`, in Hz). They are clipped to your `limits:` and
smoothed by a first-order filter with time constant `actuator_tau`.

| Field | Effect on the wings |
|---|---|
| `freq` | wingbeat frequency (Hz) |
| `stroke_amp` | stroke amplitude Φ: half the peak-to-peak sweep |
| `stroke_offset` | mean stroke angle: the centre of the sweep |
| `feather_amp` | how far the wing rotates about its span axis during each stroke |
| `feather_bias` | constant extra feather (pitch) angle of the wing |
| `stroke_plane` | tilt of the stroke plane, added to `stroke_plane_deg` |
| `*_diff` (amp, offset, feather amp, feather bias) | asymmetry between left and right wings |
| `fore_aft_amp_diff` | front pair amplitude minus rear pair amplitude (two pairs only) |
| `elevator`, `rudder` | tail surface deflections (zero if the surface does not exist) |
| `fold`, `fold_diff`, `fold_stroke` | hand fold about the wrist (wings with a `wrist` only): steady, left minus right, and extra fold peaking at mid-upstroke |
| `tail_fan` | horizontal tail area factor, within `tail.fan_min`..`fan_max` (no unit) |

The `Command` docstring in [`ornizoo/controller.py`](ornizoo/controller.py)
gives the exact formulas, and [docs/physics.md](docs/physics.md#wing-kinematics)
derives them.

#### Sign conventions that trip people up

These come from the `Command` and `Observation` docstrings:

- **"_diff" fields are always left minus right.** Each wing gets ±diff/2.
  `fore_aft_amp_diff` is front pair minus rear pair.
- **Pitch and pitch rate have opposite signs.** `euler[1] > 0` means nose
  **up**, but `omega[1] > 0` means the nose is pitching **down**, and a torque
  `T_y > 0` is nose-down. So the pitch rate (nose up positive) is `-omega[1]`.
- Roll: `euler[0] > 0` and `omega[0] > 0` both mean right wing down. Yaw:
  `euler[2] > 0` and `omega[2] > 0` both mean nose left.
- `elevator > 0` = trailing edge up = **nose-up** moment. `rudder > 0` =
  trailing edge left = **nose-left** moment.
- `stroke_offset > 0` swings **both** wing tips forward (horizontal stroke) or
  up (vertical stroke).
- `airspeed[0] > 0` means flying forward through the air.
- In hover-style models, `feather_amp` is usually **negative**:
  `-(90° - alpha_mid)` with `feather_neutral_deg: 90`.
- YAML uses degrees, Python uses radians. Use `math.radians`.

The `Command` docstring also contains a measured table of which field changes
which force or torque, on two test models: a 19 g hover type and a 400 g bird
type. A few rows:

| Field (+5°) | Hover type, still air | Bird type, 12 m/s |
|---|---|---|
| `stroke_amp_diff` | roll right (T_x +) | weak yaw right |
| `stroke_offset` | nose up (T_y −) | weak |
| `feather_bias_diff` | yaw left (T_z +) | roll right (T_x +) |
| `elevator` | (no tail) | nose up (T_y −) |
| `rudder` | (no tail) | nose left (T_z +) |

**Measure these on your own model.** Many torques come from a force acting at
the wing hinge, which is offset from the CoM, so moving the hinge can change a
sign.

#### Measuring control derivatives with `wind_tunnel`

`wind_tunnel` holds the body still in an airflow, flaps the wings with a given
command, and averages the force and torque over several wingbeats (gravity not
included). Comparing two commands tells you what a field does:

```python
import math
from ornizoo import Command, load_model, wind_tunnel

spec = load_model("models/<your_model>").spec
airspeed = (spec.cruise_speed, 0.0, 0.0)          # body frame, +x = flying forward
base = wind_tunnel(spec, Command(), airspeed=airspeed)
test = wind_tunnel(spec, Command(stroke_amp_diff=math.radians(5)), airspeed=airspeed)

print("lift / weight at defaults:", base.force[2] / base.weight)
print("force change / weight:    ", (test.force - base.force) / base.weight)
print("torque change / (W b):    ", (test.torque - base.torque) / (base.weight * spec.wingspan))
print("power at defaults (W):    ", base.power)
```

Run it as a separate script, not inside your controller. A first goal is
`base.force[2] / base.weight` close to 1 for a hoverer. For a forward flyer,
aim for lift close to 1 and `force[0]` close to 0 at the cruise speed.
`wind_tunnel` also accepts `euler=` and `omega=` (for example, to measure the
damping from a pitch rate) and `cycles=`.

#### A worked example

A hover controller that holds altitude with frequency, pitch with stroke
offset, and roll with the left/right amplitude difference. With the template's
`model.yaml`, it passes `ornizoo check`, and it survives well beyond the calm
phase of the gust challenge:

```python
import math

from ornizoo.controller import PID, BaseController, Command, Observation


class Controller(BaseController):
    def __init__(self, spec, task=None):
        super().__init__(spec, task)
        self.hold_z = None   # altitude to hold when the challenge gives no target
        self.alt = PID(kp=4.0, ki=1.0, kd=2.0, out_limit=8.0, i_limit=2.0)
        self.pitch = PID(kp=0.6, kd=0.08, out_limit=math.radians(20))
        self.roll = PID(kp=0.6, kd=0.08, out_limit=math.radians(20))

    def act(self, obs: Observation) -> Command:
        if self.hold_z is None:
            self.hold_z = obs.pos[2]
        target_z = obs.target[2] if obs.target is not None else self.hold_z
        roll, pitch, _ = obs.euler

        # More flapping frequency = more lift.
        d_freq = self.alt(target_z - obs.pos[2], self.dt, d_error=-obs.vel[2])
        # stroke_offset > 0 gives a nose-UP torque. Pitch rate (nose up) is
        # -omega[1], so the derivative of the error -pitch is +omega[1].
        offset = self.pitch(-pitch, self.dt, d_error=obs.omega[1])
        # stroke_amp_diff > 0 rolls the right wing down (positive roll).
        amp_diff = self.roll(-roll, self.dt, d_error=-obs.omega[0])
        return Command(freq=self.spec.defaults.freq + d_freq,
                       stroke_offset=offset, stroke_amp_diff=amp_diff)
```

`PID` is a small helper in `ornizoo.controller`. Passing `d_error` (the
measured rate of change of the error) avoids a derivative kick when the target
jumps.

### 5. Check the model

```bash
ornizoo check models/<your_model>
```

This runs three checks:

1. `model.yaml` parses and obeys the fairness rules.
2. `controller.py` passes a static lint: allowed imports only, no banned names,
   and a `class Controller` with an `act` method.
3. A 1 s smoke flight (the calm start of the gust challenge) runs without
   exceptions or NaN. A crash is not an error here.

On success it prints `OK (spec valid, controller lint clean, 1 s smoke flight
passed)`. Otherwise it lists every problem and exits with an error.

### 6. Watch it fly

```bash
ornizoo view models/<your_model>                       # MuJoCo viewer, slowed down so the wingbeat is visible
ornizoo view models/<your_model> --challenge agility   # watch a real challenge episode
ornizoo fly models/<your_model> --seconds 5            # text log: position, attitude, power
ornizoo fly models/<your_model> --challenge gust --seconds 20
```

`view` needs a display. It restarts the flight after a crash (or when the
challenge ends the episode), and it accepts `--challenge`, `--slowmo`,
`--altitude`, `--seconds` and `--debug-colors`. On macOS, start it with `mjpython -m
ornizoo.cli view models/<your_model>`, because MuJoCo's interactive viewer
requires `mjpython` there. `fly` prints a table every `--every` seconds (0.5 by
default) and a summary line with the energy used and the mean power. Both
commands start at (0, 0, 20) m like the challenges. `--altitude` changes the
start altitude of a free flight; `--challenge gust`, `soaring` or `agility`
replays that challenge's episode (task dict, targets, wind, battery; gust
uses seed 1) instead of flying free.

#### Give it a look (optional)

The viewer, `render_gif` and the showcase renders draw your model with a
procedural visual model built from your `model.yaml`: the body from
`body.length` and `body.radius`, the wings on your own planform (span, chord,
taper), moving exactly as they are simulated. The optional `visual:` block
picks a style and colours:

```yaml
visual:
  style: bionic_bird     # generic | bird | mecha_bird | hummingbird | dragonfly |
                         # bionic_bird | bionic_hummingbird | bionic_dragonfly
  colors: {body: "#2b2e33", wing: "#4d5259d0", accent: "#0d99f2"}
  proportions: {head: 1.1, tail: 1.2}
```

The template documents every key. The block is **purely cosmetic**: the
visual meshes have no mass and no collisions, so it cannot change a score
(the physics uses the explicit mass and inertia and the invisible fuselage
capsule for ground contact). Without the block, or with a style the zoo does
not know, the model gets the generic look. `ornizoo view --debug-colors`
paints the left wings blue and the right wings red, which helps when you
debug roll and yaw commands.

You may also ship your own mesh files (`visual.body_mesh`, `visual.wing_mesh`:
`.obj`, `.stl` or `.msh` in your model folder). Only use meshes you made or
whose licence allows redistribution under the zoo's MIT licence, and credit
the author in your model's README.

### 7. Score it

```bash
ornizoo run models/<your_model> --challenge all --json results/<your_model>.json
```

This flies all five challenges, prints one line per challenge, and writes the
results file. A full run simulates up to 335 s of flight (3 × 65 s of gust,
60 s of soaring, 20 s of agility, 60 s of efficiency), so expect a few
minutes. While you iterate, run a single challenge with `--challenge gust`
(or `soaring`, `agility`, `efficiency`, `featherweight`). With `--json`, challenges you did not run this time are kept
from the existing file. `--plot flight.png` saves top and side views of the
trajectories, and needs `pip install -e ".[plot]"`. `ornizoo run` exits with
status 1 if any challenge raised an error.

**About the results file:**

- It contains no timestamps or machine information, and every float is rounded
  to 4 decimal places (mass to 3), so identical code gives an identical file.
  It records the `ornizoo_version` it was made with.
- Floating-point results can still differ slightly between operating systems,
  CPUs and library versions. **CI on Linux is the reference**, with the exact
  mujoco and numpy versions pinned in [`constraints-ci.txt`](constraints-ci.txt).
  Install with `pip install -c constraints-ci.txt -e .` to get the same
  versions locally. If your local file still differs from the one CI
  computes, the CI log prints the recomputed file. Copy it into
  `results/<your_model>.json` and push again.
- Committing the results file is optional. If you leave it out, CI still scores
  your model and shows the scores on the pull request, and the leaderboard
  workflow writes the file after the merge.

### 8. Preview the leaderboards

```bash
ornizoo leaderboard
```

This rewrites `leaderboards/*.md` from every `results/<folder>.json` of a
non-template model folder, as they are (even if stale). `--run-missing` first
scores models without a results file; `--rerun` re-scores every model and
overwrites its results file. Use it to see where your model would rank. Please
**do not commit the changes to `leaderboards/`**. A workflow regenerates them
on `main` after every merge, and leaving them out avoids merge conflicts
between pull requests.

### 9. Open the pull request

Commit `models/<your_model>/` (and `results/<your_model>.json` if you made one),
push your branch, and open a pull request. The pull request template has a
short checklist. CI then:

- runs the test suite,
- runs `ornizoo check` and all challenges on your model,
- compares the scores with your committed results file, if there is one,
- shows the score table in the run's summary page and attaches the results as
  an artifact.

A maintainer reviews your controller code before merging (see
[How scores are verified](#how-scores-are-verified)).

## Rules for entries

- **One folder per model.** A pull request adds or changes `models/<name>/`
  (`model.yaml`, `controller.py`, and optionally a short `README.md`) and
  optionally `results/<name>.json`. Please do not change other models, the
  engine or the challenges in the same pull request.
- **Allowed imports.** The controller may import only from `math`, `numpy`,
  `dataclasses`, `typing`, `ornizoo` and `__future__` (submodules included,
  for example `ornizoo.wind`). Relative imports are not allowed, so the
  controller stays a single file.
- **Banned names.** The lint rejects any use of `open`, `exec`, `eval`,
  `compile`, `__import__`, `os`, `subprocess`, `socket`, `sys`, `importlib`,
  `builtins`, `__builtins__`, `globals`, `breakpoint` and `input`, whether as a
  call, an attribute, an import or a plain identifier. A variable called
  `input` is also rejected, so pick another name.
- **Determinism.** The same code must give the same scores on every run. Do
  not use unseeded randomness. If you need random numbers, create a generator
  with a fixed seed, such as `np.random.default_rng(0)`. Never read the wall
  clock. Use `obs.t`.
- **No loopholes.** Do not exploit bugs or gaps in the simulator, such as a
  command combination that produces free thrust, or a way around a limit. If
  you find one, please open an issue instead. A fix helps everyone, and entries
  that rely on a loophole are not merged.
- **Original work under the project licence.** Your model and controller must
  be your own work (or properly attributed and compatible), and you agree to
  release them under the [MIT licence](LICENSE).
- **State the inspiration.** Fill in `inspiration:` with the real animal
  (species if you can) or the real robot your model is based on, and use
  `description:` to say how it is set up and controlled.

The lint is a courtesy check that catches honest mistakes. It is **not a
security sandbox**, and nobody should rely on it as one. That is why
maintainers read the code and why CI runs models in a job with no secrets
and no write access.

## How scores are verified

- **CI re-runs every changed model** from scratch on Linux (Ubuntu, Python
  3.12, mujoco and numpy pinned by `constraints-ci.txt`). The scores are
  defined by CI with these pins. Your committed `results/<name>.json`, if
  present, must match the recomputed one exactly. If it differs, the job fails, shows a diff, and
  prints the recomputed file for you to copy.
- **Maintainers review controller code before merging.** They check that it
  follows the rules above, that it does not treat the challenges unfairly (for
  example, by hard-coding a lucky trajectory for one gust seed instead of
  reacting to the wind), and that it does nothing unexpected.
- **After the merge,** the leaderboard workflow re-runs every model on `main`
  and commits the results and the leaderboard pages. Those files are the
  official scores.

## Proposing a new challenge or a physics improvement

**Open an issue first.** Describe what you want to change and why, before
writing code.

- **A new challenge** should test a skill that the existing five do not, be
  deterministic, scale fairly across model sizes (as agility scales its gates
  with the wingspan), and have a clear score. It is a new module in
  `ornizoo/challenges/` whose docstring states the exact rules, registered in
  `ornizoo/challenges/__init__.py`. It needs tests in
  `tests/test_challenges.py`.
- **A physics change** (aerodynamics, kinematics, governor, wind), or a
  change of the pinned versions in `constraints-ci.txt`, changes the score of
  **every** model. Such a pull request must:
  - bump the version (`__version__` in `ornizoo/__init__.py` and `version` in
    `pyproject.toml`, kept equal). Results files record `ornizoo_version`,
    so this marks which physics produced them;
  - update [docs/physics.md](docs/physics.md);
  - keep or extend the tests in `tests/test_core.py`, including the sign table
    check (`test_sign_table`).

  Model authors may need to retune their controllers after a physics change.
  The leaderboard workflow re-scores all models after the merge. On the pull
  request itself, CI also re-scores every model and reports the changes as
  warnings.

## Development setup and tests

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -c constraints-ci.txt -e ".[test]"
pytest
```

Optional extras: `pip install -e ".[plot]"` adds matplotlib for
`ornizoo run --plot`, and `pip install -e ".[render]"` adds imageio for
`ornizoo.render_gif`. The GIF test is skipped when offscreen OpenGL is not
available. On headless Linux, try `MUJOCO_GL=egl` or `MUJOCO_GL=osmesa`.

The CLI is in `ornizoo/cli.py`. To add a subcommand, write an
`add_<name>(subparsers)` function and append it to `SUBCOMMANDS`. The module
docstrings throughout `ornizoo/` describe each part of the engine.

## Notes for maintainers

- `.github/workflows/ci.yml` runs contributor code with read-only permissions
  and no secrets. It never uses `pull_request_target`. Keep it that way.
- `.github/workflows/leaderboard.yml` scores the models in a read-only job. A
  second job, which runs no repository code, commits the results. See the
  comment at the top of the file.
- In the repository settings, require approval before workflows run for
  first-time contributors. Read the controller before approving the run.
