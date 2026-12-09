# The web site

`site/` is a static web site of two pages that share one top navigation:

- `site/index.html`, the **home page**: the rendered flight clips of the four
  models, their key numbers and their standing in every challenge, the five
  challenges with their current leaders, the crow hardware design and how to
  contribute a model.
- `site/leaderboard.html`, the **leaderboard and replay app**: the leaderboard
  of every challenge, and a 3D replay of every scored flight (every model on
  every challenge, gust in each of its three seeds).

It is plain HTML, CSS and JavaScript modules, with no build tooling. The only
external dependency of the app is [three.js](https://threejs.org/), loaded
from a public CDN at the version pinned in the import map of
`site/leaderboard.html`. The home page optionally loads two web fonts
(Instrument Serif, IBM Plex Mono) from Google Fonts; without them it falls back
to system serif and monospace fonts.

![The replay view: the swift in the agility slalom](media/website.png)

## The home page

All its text and numbers are written into `index.html`, so it reads the same
without JavaScript. `site/js/home.js` then refreshes every number (masses,
spans, flapping frequencies, ranks, scores, leaders) from `data/index.json`,
the file the leaderboard app reads, and adds the motion: reveals on scroll,
a slight parallax, and clips that play only while they are on screen. With
`prefers-reduced-motion` nothing moves and the clips show their first frame;
every clip's credit line also has a *Pause footage* button.
`tests/test_site.py` checks that the numbers written into the page equal the
committed site data, so update both when the scores change (rebuild the data,
then edit `index.html`, or the test tells you which number differs).

Its media are in `site/media/` (about 5 MB): the four Blender clips of
`docs/media/render/` (H.264, 540p or 720p, moved to "fast start" so they can
play while loading; the swift clip is cut to the frames where the swift is in
shot), their first frames as posters, and JPEG copies of the studio group shot,
the crow's stroboscopic sequence and two crow hardware drawings. The test
suite keeps `site/media/` under 12 MB, each clip under 2 MB, and fails on a
file the page does not use.

## What is on the leaderboard page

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
- **Deep links**: `leaderboard.html#/leaderboard/<challenge>` and
  `leaderboard.html#/watch/<challenge>/<model>[/s<seed>][?vs=<ghost model>]`,
  for example `leaderboard.html#/watch/gust/crow/s3`. The home page links each
  challenge to its leaderboard this way.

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
modules; `ornizoo site serve` sets the right types. Opening the pages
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
the three.js scene; `site/js/data.js` the file loading (shared with the home
page's `site/js/home.js`). Styles: `site/css/nav.css` (the shared top
navigation), `site/css/style.css` (the app), `site/css/home.css` (the home
page). To move to another three.js version, change the two URLs of the import
map in `site/leaderboard.html`. Keep every URL relative: the site is published
under a sub-path.
