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
| Flight path, body attitude, speed | Scenery: plants, trees, rocks, sky (Poly Haven CC0 assets), procedural ground and water |
| Wing motion: every wing pose sampled 16 times per frame from the physics steps, so the motion blur follows the real wing arcs | Materials: coated shells, translucent blades, iridescent membranes |
| Wingbeat frequency, controller reactions, challenge course (slalom gates, updraft, pace target) | Lighting (HDRI sky plus a sun lamp aligned with it), haze, camera path, lens, depth of field |
| Ornithopter geometry: the engine's own visual model (`ornizoo/visuals.py`), read at export time | Slow motion on the small flappers (stated per clip below) |

The flight is placed in the scene by a pure translation: it is never edited,
retimed within a frame, or smoothed. Only the camera follows a smoothed copy
of the track. Scores and physics are untouched; the export only reads the
simulation.

## Reproduce

### 1. Install Blender

Download the portable Windows x64 ZIP (or the Linux/macOS build) of Blender
4.2 LTS or newer from <https://www.blender.org/download/> or one of the
mirrors it lists. Check the SHA-256 against the `.sha256` file published next
to it, then unpack it. No installer or PATH change is needed. The pipeline was
written against Blender 5.2 LTS.

`render_all.py` looks for Blender in this order: `--blender PATH`, `$BLENDER`,
`~/.cache/ornithopter-zoo/blender/*/blender[.exe]`, then `PATH`.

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
# stroboscopic sequence still (8 instants of the manoeuvre in one frame):
blender -b --factory-startup -P tools/blender/render_flight.py -- \
    --flight flight.npz --scene meadow --out out/crow_seq --start 1 --seconds 2.6 \
    --sequence 8 --res 1920x1080
```

Scenes: `garden` (hummingbird: flower bed, morning sun, macro lens, shallow
depth of field), `pond` (dragonfly: golden hour, reflective rippled water,
reeds, rocks, bank vegetation), `meadow` / `hills` (crow: rolling meadow,
scattered trees, hills on the horizon, haze). The default scene follows the
model's visual style. Other useful options: `--engine eevee|cycles`,
`--samples`, `--res`, `--slowmo`, `--frames a:b`, `--seed`, `--density`,
`--save-blend`, `--inspect-assets` (list the objects, LODs and sizes of the
cached assets).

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
`SHOTS` in `render_all.py`.

## Rendering choices

* **Engines.** Clips use EEVEE (rasterised, with screen-space ray tracing and
  multi-step motion blur), and stills use Cycles (path traced, denoised). Cycles uses a GPU when
  one is usable (HIP, CUDA, OptiX, oneAPI, Metal) and the CPU otherwise.
* **Motion blur.** Every part is keyed on fractional frames (16 samples per
  frame). EEVEE renders 8 motion steps per frame, and Cycles uses 17 transform
  steps per wing, so a blurred wing sweeps its true arc instead of a straight
  smear.
* **Colour.** AgX view transform. The HDRI's own sun is clamped for lighting
  rays (camera rays still see it), and a sun lamp aligned with it casts the
  shadows, so the sun is not counted twice.
* **Scenery.** Assets are instanced through geometry nodes from collections
  that are not linked to the scene, so memory stays flat. Near trees use LOD0
  and far trees the coarsest LOD. Props stay clear of the flight path and of
  the camera's line of sight. Every prop is placed on the terrain and slightly
  sunk into it, so nothing floats.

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
