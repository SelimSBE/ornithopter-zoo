<!--
Thanks for contributing! Pick the section that matches your pull request and
delete the other one. The full guide is in CONTRIBUTING.md.
-->

## New or updated model

**Model folder:** `models/<name>/`
**Inspired by:** <!-- real animal (species if possible) or real robot -->
**Short description:** <!-- size, wing layout, how the controller works -->

- [ ] The pull request only touches `models/<name>/` and, optionally, `results/<name>.json`.
- [ ] `ornizoo check models/<name>` passes.
- [ ] I ran `ornizoo run models/<name> --challenge all --json results/<name>.json`, or I left the results file out and CI will score the model.
- [ ] `name:` in `model.yaml` matches the folder name, and `inspiration:` is filled in.
- [ ] The controller is deterministic: no unseeded randomness and no wall-clock time.
- [ ] The model does not rely on a simulator loophole. Any I found are reported as issues.
- [ ] This is my own work, and I release it under the project's MIT licence.
- [ ] I did not commit changes to `leaderboards/` (they are regenerated after merge).

## Other change (engine, challenges, docs, CI)

**Related issue:** #

- [ ] `pytest` passes.
- [ ] If this changes the physics or the scoring: the version is bumped in `ornizoo/__init__.py` and `pyproject.toml`, and `docs/physics.md` or `docs/challenges.md` is updated.
