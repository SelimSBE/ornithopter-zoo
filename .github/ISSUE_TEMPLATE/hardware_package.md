---
name: Hardware package (CAD / build docs)
about: Propose or claim a complete buildable hardware package for an ornithopter
title: "[Hardware] <name>: <one-line description>"
labels: hardware, help wanted
---

> [!WARNING]
> Hardware designs in this repo are **unvalidated engineering drafts**.
> Do not print, cut, order parts or build anything until the package is
> explicitly marked "validated - safe to build".

**Target ornithopter**
<!-- Which model does this package implement? models/<name>/model.yaml is the
source of truth for geometry, masses and flapping parameters. For a new
species, link the issue that adds the sim model first. -->

**The mechanism at the heart of it**
<!-- Every package has one hard problem that shapes everything else: the
dragonfly's four-wing phasing, the swift's folding wrist, the hummingbird's
differential steering... What is it here, and what is your first idea for it? -->

**Package contents (same shape as hardware/crow/)**
- [ ] `BUILD.md` - safety, tools, print/cut lists, sub-assembly order, bench tests, CG balancing, first-flight checklist
- [ ] `DESIGN.md` - architecture, articulations, drivetrain, wing structure, tail, fuselage, electronics, mass budget & CG, power/endurance, gaps vs the sim, assumptions, known risks
- [ ] `STRUCTURAL.md` - targets, failure modes, spar sizing, natural frequencies, bench test plan, sources
- [ ] `CONTROL.md` - channels, Command-field -> channel mixing table, loop rates, firmware path
- [ ] `BOM.md` + `BOM.csv` - real, buyable parts with quantities and prices
- [ ] `cad/` - one parametric generator per part, plus `assembly.py`, `params.py`, `fit.py`
- [ ] `calc/` - mass budget, drivetrain, structural, linkage, materials
- [ ] `data/` - generated JSON + assembly meshes; `img/` - rendered figures; `print/` - STL per part + assembly; `step/` - STEP per part + assembly

**The metrics that must pass (see tests/test_hardware_crow.py for the pattern)**
- [ ] **Collision / clearance tests**: the fit sweep covers the full flapping motion - no part-to-part interference, enclosed parts clear the shell, pass-through openings clear
- [ ] **Sim-fidelity tests**: planform, stroke planes, phase offsets and linkage stroke match `models/<name>/model.yaml`
- [ ] **Mass tests**: the mass budget adds up; the total is within the design budget
- [ ] **CAD tests**: every part builds from its generator; docs, params and BOM agree; generated reports are current
- [ ] **Structural & drivetrain tests**: targets reported, energy balance closes, design margin met
- [ ] **Whole `pytest` suite green**; CI reproduces every artifact deterministically

**Are you building it?**
- [ ] Yes - assign me, I am working on it (comment with your plan).
- [ ] No - this is a proposal for someone else.

**Anything else**
<!-- Sketches, references to real birds/robots, questions. -->
