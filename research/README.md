# Research

Central, curated knowledge base for the design decisions behind the zoo:
what real birds, bats and insects do, what wind-tunnel and CFD studies
measured, and what that means for our `models/` and `hardware/` packages.

This folder **distils the project's design studies** into the reference
tables a designer actually needs, plus the external evidence behind them.

## Topics

| Folder | Question it answers |
|---|---|
| [feathers/](feathers/README.md) | Which feather mechanisms actually matter (slots, upstroke opening, morphing, texture...) and which don't |
| [surfaces/](surfaces/README.md) | What to make an artificial feather / blade surface from: films, ribs, foams, sandwiches, real feathers - with stiffness, mass, cost |
| [planforms/](planforms/README.md) | How many blades, how wide, feathered vs membrane wing, the hybrid layout |

## Confidence tags

Every number keeps the tag it had in the source study:

- **[S]** read in the cited source (page or PDF opened)
- **[SS]** from a search excerpt of a source that could not be opened (weaker)
- **[P]** from the project's own files
- **[C]** calculated in the study
- **[E]** estimate or memory, not checked
- **[J]** judgement

## Rules for contributing research

1. **Every claim carries a tag and a source.** If you cannot point to the
   number, the number does not go in.
2. **No PDFs in the repo.** Cite a DOI, an arXiv/PMC id or an open-access
   URL.
3. Numbers that disagree both go in, with a note on why they might
   differ (Reynolds number, setup, species). Do not silently average
   conflicting measurements.
4. Each topic file ends with **Design takeaways** - what `model.yaml`
   fields, hardware parameters or tests this informs.
5. Add or correct a number via an issue or PR, and refresh the distilled
   table in the same change.

## Guiding principle (owner, 2026-12-11)

> The purpose of this project is not to replicate a crow but to make an
> optimised ornithopter - a thorough study of every decision made.

Every design decision should have a stated basis: optimised, compared
against alternatives, tested, or openly marked as an untested assumption.
