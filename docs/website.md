# The web site

`site/` is a static web page: the leaderboard of every challenge, and a 3D
replay of every scored flight (every model on every challenge, gust in each of
its three seeds). It is plain HTML, CSS and JavaScript modules, with no build
tooling. The only external dependency is [three.js](https://threejs.org/),
loaded from a public CDN at the version pinned in the import map of
`site/index.html`.

![The replay view: the swift in the agility slalom](media/website.png)

## What is on the page

- **Leaderboards**: one table per challenge with rank, mass, score, the key
  metrics from the results details, the outcome (completed, crashed, not
  qualified) and the same note as `leaderboards/*.md`. The overview lists every
  model's score and rank in each challenge side by side (the project defines
  no combined score) and the values the fairness rules limit.
- **Replays**: the real simulated flight with the engine's own geometry and
  colours; wings, folding hands and tail feathers move exactly as the
  simulation computed them. Play, pause, scrub, speed 0.1x to 2x, chase, orbit
  and side cameras, a telemetry HUD, the running score, and the challenge's
  scene: gates (agility), pace target, fail radius and wind (gust,
  featherweight), the updraft ribbon (soaring), the altitude window
  (efficiency). Another model can be shown as a translucent ghost.
- **Deep links**: `#/leaderboard/<challenge>` and
  `#/watch/<challenge>/<model>[/s<seed>][?vs=<ghost model>]`, for example
  `#/watch/gust/crow/s3`.

## Build the data

```bash
ornizoo site build            # or: python -m ornizoo.website build
```

This flies every model on every challenge with the challenges' own code and
seeds (as `ornizoo leaderboard --rerun`; about 5 minutes with 4 parallel
jobs, `--jobs N` to change) and writes `site/data/`:

| File | Contents |
|---|---|
| `index.json` | challenges (rules, description), models (mass, fairness values), ranked leaderboards (built with `ornizoo.leaderboard`'s ranking and notes), the list of replays |
| `models/<model>.bin` | the engine's visual geometry (meshes, normals, texture coordinates, palette texture, material colours) |
| `replays/<challenge>/<model>[-s<seed>].bin` | body pose and the pose of every visual part relative to the body (at least 12 samples per wingbeat), telemetry at 30 Hz, the challenge's scene |

The build fails if a replay does not reproduce the scored flight (its track
must equal the track the challenge scored, and its running score must end on
the challenge score). It prints a warning if the scores differ from the
committed `results/*.json`. The whole folder is about 22 MB; replays are only
downloaded when watched. The binary format is described at the top of
`ornizoo/website.py`.

Options: `--only crow swift` (some models), `--challenges agility gust`, and
`--quick` (shortened episodes and one gust seed, for a fast preview; the page
then shows a banner saying the scores are not the official ones).

Rebuild the data whenever a model, the engine or a challenge changes, so the
page shows the same scores as `leaderboards/`.

## Serve it locally

```bash
ornizoo site serve            # http://127.0.0.1:8000/
```

or `python -m http.server` from inside `site/`. On some Windows machines the
registry maps `.js` to `text/plain`, and browsers then refuse the JavaScript
modules; `ornizoo site serve` sets the right types. Opening `index.html`
directly as a file does not work: browsers do not let a `file://` page fetch
its data.

## Publish on GitHub Pages

The page only needs `site/` served as static files, with `site/data/`
built. Either:

- **From a branch**: Pages serves a branch's root or its `docs/` folder only,
  so copy the contents of `site/` (with `site/data/` built) to the root of a
  `gh-pages` branch and choose that branch in *Settings, Pages, Deploy from a
  branch*.
- **With a workflow** (recommended): a job that installs the package with the
  pinned versions of `constraints-ci.txt`, runs `ornizoo site build`, and
  deploys `site/` with `actions/upload-pages-artifact` and
  `actions/deploy-pages`. Run it after the leaderboard workflow, so the page
  and `leaderboards/` show the same scores. Like the scoring job, it runs
  contributors' controllers: give it no secrets beyond the Pages deployment
  token.

All paths in the page are relative, so it works at
`https://selimsbe.github.io/ornithopter-zoo/` as well as at a domain root.

## Changing the page

`site/js/app.js` holds the routing, the tables and the HUD; `site/js/viewer.js`
the three.js scene; `site/js/data.js` the file loading. To move to another
three.js version, change the two URLs of the import map in `site/index.html`.
