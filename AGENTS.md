# AGENTS.md

Guidance for AI coding agents working in this repository.

## What this project is

ornithopter-zoo is an open library of flapping-wing (ornithopter) models.
Each model is a folder `models/<name>/` with a `model.yaml` (the aircraft,
declarative) and a `controller.py` (a single-file Python controller). Every
model flies the same five scored challenges in the same MuJoCo-based
simulator, and results feed public leaderboards. There is also a hardware
program (`hardware/`), currently one buildable CAD package for the crow.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -c constraints-ci.txt -e ".[test]"
```

Python 3.10+. `constraints-ci.txt` pins the exact mujoco/numpy versions CI
uses; use it so local scores match CI.

## Common commands

| Task | Command |
|---|---|
| Run the full test suite | `pytest` |
| Validate a model (spec + lint + 1 s smoke flight) | `ornizoo check models/<name>` |
| Score a model on all five challenges | `ornizoo run models/<name> --challenge all --json results/<name>.json` |
| Watch a model fly (needs a display) | `ornizoo view models/<name>` |
| Free-flight text log | `ornizoo fly models/<name> --seconds 5` |
| Regenerate leaderboard pages (do NOT commit) | `ornizoo leaderboard` |
| Rebuild the static site data | `ornizoo site build` |

On macOS, the viewer needs `mjpython -m ornizoo.cli view ...`.
`pip install -e ".[plot]"` adds matplotlib; `pip install -e ".[render]"`
adds imageio for GIF rendering.

## Repository layout

- `ornizoo/` - the engine: `spec.py` (model.yaml parsing + fairness rules),
  `sim.py`, `aero.py`, `kinematics.py`, `controller.py` (BaseController,
  Command, Observation, PID), `challenges/`, `cli.py`, `website.py`.
- `models/` - the ranked models (crow, dragonfly, hummingbird, swift) plus
  `_template/` (documented starting point; never ranked).
- `hardware/<name>/` - buildable hardware packages: `BUILD.md`, `DESIGN.md`,
  `STRUCTURAL.md`, `CONTROL.md`, `BOM.*`, `cad/`, `calc/`, `data/`, `img/`,
  `print/` (STL), `step/` (STEP). Reference: `hardware/crow/`.
- `tests/` - pytest suite, including `test_hardware_crow.py` (collision /
  clearance, mass, sim-fidelity pattern that new hardware packages copy).
- `docs/` - `physics.md` (equations + fairness rules), `challenges.md`,
  `wing-design.md`, `rendering.md`, `website.md`.
- `research/` - distilled design evidence with confidence tags.
- `site/` - the static website (leaderboards, 3D replays).
- `results/` - one `<name>.json` per model; deterministic, CI-recomputed.

## Conventions you must follow

- **Units are SI** (m, kg, s, Hz). Angles: **degrees in YAML, radians in
  Python** (`math.radians`).
- **Determinism**: no unseeded randomness (`np.random.default_rng(0)` if
  needed), never the wall clock - use `obs.t`. CI must reproduce scores
  exactly on Linux.
- **Controllers**: single file, class `Controller(BaseController)` with
  `act(obs)`. Imports limited to `math`, `numpy`, `dataclasses`, `typing`,
  `ornizoo`, `__future__`. Banned: `open`, `exec`, `eval`, `os`, `sys`,
  `socket`, `subprocess`, `importlib`, `globals`, `breakpoint`, `input`.
- **One concern per PR**: a model PR touches only `models/<name>/` (+
  optionally `results/<name>.json`). Do not commit changes to
  `leaderboards/` - a workflow regenerates them after merge.
- **Physics changes** change every model's score: they must bump
  `__version__` in `ornizoo/__init__.py` and `version` in `pyproject.toml`
  (kept equal), update `docs/physics.md`, and keep `tests/test_core.py`
  (including the sign-table test) green.
- **New challenges** live in `ornizoo/challenges/` with tests in
  `tests/test_challenges.py`. Open an issue before writing one.
- **Hardware** is pre-validation: nothing under `hardware/` is cleared for
  physical builds yet. Do not mark anything "validated - safe to build".

## Tests worth knowing about

- `tests/test_core.py` - engine regressions, fairness rules, crash on
  ground contact.
- `tests/test_challenges.py` - challenge determinism and scoring.
- `tests/test_hardware_crow.py` - the hardware quality bar: fit/collision
  sweeps, mass budget, CAD builds, docs-params-BOM consistency, report
  freshness.

## Where to read more

- `CONTRIBUTING.md` - the full contribution walkthrough (model submission,
  scoring verification, rules for entries).
- `docs/physics.md` - the aerodynamic model and every fairness rule with
  its reason.
- `docs/challenges.md` - exact rules of the five challenges.
- `research/` - why the designs look the way they do.
- Issue templates cover bugs, new model ideas and hardware packages.
