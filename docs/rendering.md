# Realistic renders (Blender)

The realistic renders show the real simulated flights of the zoo's models in
photographic scenery rendered with [Blender](https://www.blender.org). The
pipeline has three steps:

1. **Export** a flight from the simulator: `python -m ornizoo.export`
   (`ornizoo/export.py`).
2. **Render** it in Blender, headless: `tools/blender/render_flight.py`.
3. **Make media** (GIF, WebP, montages) from the rendered frames:
   `tools/blender/render_all.py`, which also runs steps 1 and 2 for every model.

## What is real and what is art

| Real (from the simulation) | Art (added for the picture) |
|---|---|
| Flight path, body attitude, speed | Scenery: plants, trees, rocks, sky (Poly Haven CC0 assets), procedural ground and water; the studio backdrop |
| Wing motion: every wing pose sampled 16 times per frame from the physics steps, so the motion blur follows the real wing arcs | Materials: glossy body shell, matte translucent foam feather blades, clear thin-film membranes |
| Wingbeat frequency, controller reactions, challenge course (slalom gates, updraft, pace target) | Lighting (HDRI sky plus a sun lamp aligned with it), haze, camera path, lens, depth of field |
| Ornithopter geometry and colours: the engine's own visual model (`ornizoo/visuals.py`), read at export time | Slow motion on the small flappers (hummingbird 2.5x, dragonfly 2x) |
| Sizes, in every image except the studio group shot | Studio group shot: the models are frozen at a wings-spread instant of their own flights, then staged: the swift, dragonfly and hummingbird are scaled up and posed (and may be banked) beside the crow, so it is **not to scale** |

The flight is placed in the scene by a pure translation: it is never edited,
retimed within a frame, or smoothed. Only the camera follows a smoothed copy
of the track. Scores and physics are untouched; the export only reads the
simulation.

## Reproduce

### 1. Install Blender

Install Blender 4.2 LTS or newer from <https://www.blender.org/download/>
(installer or portable ZIP). The pipeline was developed and tested with
Blender 5.3.1 on Windows; no add-ons are needed.

`render_all.py` looks for Blender in this order:

1. `--blender PATH`
2. the `BLENDER` environment variable
3. `~/.cache/ornithopter-zoo/blender/*/blender[.exe]` (a portable copy in the cache)
4. the usual install folders: `C:\Program Files\Blender Foundation\Blender*\blender.exe`
   (newest version first), `/Applications/Blender.app`, `/usr/bin/blender`,
   `/snap/bin/blender`
5. `blender` on `PATH`

To run `render_flight.py` by hand, call that executable directly (for example
`"C:\Program Files\Blender Foundation\Blender 5.3\blender.exe" -b -P ...`).

### 2. Download the assets

```bash
python tools/fetch_assets.py          # about 360 MB, CC0, from the Poly Haven API
python tools/fetch_assets.py --check  # verify the cache (sizes and MD5)
```

The assets listed in `tools/assets_manifest.json` go to a cache outside the
repository: `$ORNIZOO_CACHE/assets`, else `$XDG_CACHE_HOME/ornithopter-zoo/assets`,
else `~/.cache/ornithopter-zoo/assets` (`--cache DIR` overrides). File URLs,
sizes and MD5 checksums come from the official API
(`https://api.polyhaven.com/files/<id>`). Only `dl.polyhaven.org` URLs are
accepted. Files already in the cache with the right checksum are skipped, so
re-running the script is safe. Nothing is ever downloaded into the repository.

### 3. Export a flight

```bash
python -m ornizoo.export models/crow --challenge agility --seconds 6 --out flight.npz
python -m ornizoo.export models/hummingbird --challenge tour --seconds 7 --out hb.npz
```

`--challenge` is `free` (default), `tour` (a short hover route for hoverers,
`ornizoo.showcase.TourCourse`) or a flying challenge (`agility`, `gust`,
`soaring`). The episode is flown with the model's own controller by the
challenges' own loop (`EpisodeRunner`). `--fps` (default 30) and `--subframes`
(default 16) set the sampling. The `.npz` file holds per-sample body and part
poses, the wing visual state (fold, feather-valve opening, camber, tail fan;
neutral values until the engine provides them), the course target, the
challenge context, and the meshes, colours and material hints of the engine's
visual model. The format is documented in the `ornizoo/export.py` docstring.

### 4. Render

```bash
blender -b --factory-startup -P tools/blender/render_flight.py -- \
    --flight flight.npz --scene meadow --out out/crow --start 0.5 --seconds 5
# hero still (Cycles, 1920x1080):
blender -b --factory-startup -P tools/blender/render_flight.py -- \
    --flight flight.npz --scene meadow --out out/crow_still --still 1920x1080 --still-time 2.5
# stroboscopic sequence still (5 instants of the manoeuvre in one frame,
# side-on, framed to the path; a short window keeps the birds large):
blender -b --factory-startup -P tools/blender/render_flight.py -- \
    --flight flight.npz --scene meadow --out out/crow_seq --start 1.62 --seconds 0.48 \
    --sequence 5 --res 1920x1080
```

Scenes:

* `garden` (hummingbird): flower bed, morning sun, macro lens, shallow depth of field.
* `pond` (dragonfly): dusk, backlit, reflective rippled water, reeds, rocks, bank vegetation.
* `meadow` / `hills` (crow, swift): rolling meadow, groups of trees, hills on the horizon, aerial haze.
* `studio` (any model, no assets needed): near-black backdrop, a faint grid
  floor that fades into the dark, and four area lights riding with the
  camera: key, a strong rim behind the model (the backlit glow of the
  blades), a kicker and a soft fill. Cycles light linking restricts them to
  the models, so the floor stays dark; a soft top light makes a pool on the
  floor. The single-model studio stills are seen from behind and above at a
  level wings-spread instant, without motion blur, so the whole planform
  reads.

The default scene follows the model's visual style. Stills are sharp on the
body: the camera is frozen and only the wings keep a hint of motion blur
(`--shutter 0` turns it off). Other useful options:

* `--engine eevee|cycles`, `--samples`, `--res`, `--slowmo`, `--frames a:b`
* `--camera azimuth=..,elevation=..,distance=..,fstop=..,look_z=..` (camera overrides)
* `--still-time T --exact-time` (exact instant instead of the nearest wings-spread one)
* `--extra FLIGHT.npz:t:fwd:left:up:yaw[:scale[:roll[:key_gain]]]` (pose another model in a still; used for the group shot; `key_gain` adds a key light on that model only, for a darker model)
* `--shutter S` (shutter in frames; 0 turns motion blur off)
* `--seed`, `--density`, `--save-blend`
* `--inspect-assets` (list the objects, LODs and sizes of the cached assets)

The clip goes to `out/frames/f_0001.png ...` and `out/clip.mp4` (Blender's
bundled FFmpeg, H.264). Render times per frame are printed and saved in
`out/render_info.json`.

The script stops with a clear message if an asset is missing, and
`render_all.py` stops with a clear message if Blender is missing.

### All models at once

```bash
python tools/blender/render_all.py               # export + render + media -> docs/media/render/
python tools/blender/render_all.py --media-only  # rebuild GIF/WebP/montages only
```

The work files (flights, frames, logs) go to `~/.cache/ornithopter-zoo/render`.
The shots (challenge, clip window, slow motion, still time) are set in
`SHOTS` in `render_all.py`, and the group shot in `GROUP`. Per model the media
are `<model>.png` (nature still), `<model>_studio.png`, `<model>.mp4`,
`<model>.gif` and `<model>.webp`; plus `crow_sequence.png` (a banked turn),
`swift_sequence.png` (the slalom), `studio_group.png` and `hero.png` (the
group shot) and `hero.gif` (2x2 montage of the four clips, built only once all
four clips exist).

Typical times on the development machine (Cycles CPU, 12 cores): a 1920x1080
nature still 2.5 to 6 minutes (the garden is the slowest), a studio still
about 1 minute, a 1280x720 garden or pond clip frame 35 to 60 s, a 960x540
meadow clip frame about 35 s, a sequence still 6 to 8 minutes. A full run
with clips takes about six hours; run it overnight, or use
`--kinds still,studio` first.

## Rendering choices

* **Engine.** Everything is rendered with Cycles on the CPU (path traced,
  OpenImageDenoise). Measured on the development machine (Ryzen AI 9 365,
  Radeon 880M iGPU), one 960x540 meadow frame:

  | Engine | Time per frame |
  |---|---|
  | EEVEE, 64 samples, 4 motion steps | 44 s |
  | EEVEE, 32 samples, 2 motion steps | 21 s |
  | Cycles on the iGPU (HIP), 64 samples | 45.5 s |
  | Cycles on the CPU, 64 samples (lighter scene) | 15.4 s |

  EEVEE also lost the sky when a world volume was used. On this machine,
  Cycles on the CPU was as fast or faster and looks better. `--engine eevee`
  and `--device gpu` remain available. The cost of the meadow is the
  alpha-masked tree leaves (hiding the trees cuts a frame from 37 s to 11.5 s).
* **Motion blur.** Every part is keyed on fractional frames (16 samples per
  frame), and Cycles uses several transform steps per wing, so a blurred
  wing sweeps its true arc instead of a straight smear.
* **Materials.** The body shell is glossy with a clear coat. The feather
  blades are matte foam: mostly diffuse, about 40 % diffuse transmission, so
  they glow when backlit and overlaps read darker, with a little
  see-through. The leading-edge panel has only a light coat. Insect membranes
  are a clear film: a faintly tinted transparent layer and a thin-film
  specular layer. The engine's colours (sRGB) are converted to linear once
  and capped at 80 % albedo, as real white foam and plastic are, so sunlit
  white keeps its shading.
* **Geometry check.** `--view top|bottom|side|front` renders an orthographic
  view in the model's body frame, for comparing feather by feather with the
  engine's own view. The export carries every visual body, including the
  folding hands and the fanned tail feathers, posed exactly as
  `Simulation.update_visuals` poses them (a unit test checks this).
* **Colour.** AgX view transform. The HDRI's own sun is clamped for lighting
  rays (camera rays still see it), and a sun lamp aligned with it casts the
  shadows, so the sun is not counted twice.
* **Scenery.** Assets are instanced through geometry nodes from collections
  that are not linked to the scene, so memory stays flat. Near trees use LOD0
  and far trees the coarsest LOD. Props stay clear of the flight path and of
  the camera's line of sight. Every prop is placed on the terrain and slightly
  sunk into it, so nothing floats.

## Known limitations

* The models are the engine's visual model, as is: simple shapes, a few
  details (such as the hummingbird's joint rod and beads) that read as
  mechanical in close-up.
* Fast insect wings: at the dragonfly's wingbeat a hind wing can show as a
  faint ghost in the clip's motion blur.
* The meadow and hills scenes are slow on a CPU because of the alpha-masked
  tree leaves.
* The ground is procedural: on the nearest metres it looks smooth next to the
  scanned plants. A photoscanned ground texture would help.
* The group shot is staged and not to scale.

## Asset credits and licences

All scenery assets come from [Poly Haven](https://polyhaven.com) and are
released under **CC0 1.0** (public domain). Credit is not required but is given
here gladly:

| Asset | Authors |
|---|---|
| [Autumn Field (Pure Sky)](https://polyhaven.com/a/autumn_field_puresky) | Jarod Guest, Sergej Majboroda |
| [Belfast Sunset (Pure Sky)](https://polyhaven.com/a/belfast_sunset_puresky) | Greg Zaal, Dimitrios Savva, Jarod Guest |
| [Bloem Field Sunrise](https://polyhaven.com/a/bloem_field_sunrise) | Jenelle van Heerden, Greg Zaal |
| [Island Tree 01](https://polyhaven.com/a/island_tree_01) | Rob Tuytel, Rico Cilliers |
| [Island Tree 02](https://polyhaven.com/a/island_tree_02) | Rob Tuytel, Rico Cilliers |
| [Tree Small 02](https://polyhaven.com/a/tree_small_02) | Rico Cilliers |
| [Shrub 01](https://polyhaven.com/a/shrub_01), [Shrub 03](https://polyhaven.com/a/shrub_03) | Rico Cilliers |
| [Grass Medium 01](https://polyhaven.com/a/grass_medium_01) | Rob Tuytel, Rico Cilliers |
| [Grass Medium 02](https://polyhaven.com/a/grass_medium_02) | Rico Cilliers |
| [Fern 02](https://polyhaven.com/a/fern_02) | Rob Tuytel, Rico Cilliers |
| [Dandelion 01](https://polyhaven.com/a/dandelion_01) | Rob Tuytel, Rico Cilliers |
| [Periwinkle Plant](https://polyhaven.com/a/periwinkle_plant) | Amal Kumar |
| [Celandine 01](https://polyhaven.com/a/celandine_01) | Rob Tuytel, Rico Cilliers |
| [Flower Gazania](https://polyhaven.com/a/flower_gazania) | James Ray Cock, Jenelle van Heerden |
| [Boulder 01](https://polyhaven.com/a/boulder_01) | Rico Cilliers |
| [Rock Moss Set 01](https://polyhaven.com/a/rock_moss_set_01) | Kless Gyzen |
| [Mountainside](https://polyhaven.com/a/mountainside) | Dario Barresi, Rico Cilliers |

Blender is free software under the GNU GPL. The rendered images and videos in
`docs/media/render/` are part of this project and fall under its licence.
