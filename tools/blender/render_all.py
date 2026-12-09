"""Run the whole realistic-render pipeline: export, Blender, media.

    python tools/blender/render_all.py                    # every model -> docs/media/render/
    python tools/blender/render_all.py --only crow --skip-clips
    python tools/blender/render_all.py --media-only       # rebuild GIF/WebP/montages from renders

For each model in :data:`SHOTS`: export its flights (``python -m
ornizoo.export``), then in Blender (``tools/blender/render_flight.py``,
Cycles) render the nature clip, the 1920x1080 nature still, the 1920x1080
studio still and, for the crow, the stroboscopic sequence still; then the
studio group shot (:data:`GROUP`). Media written to ``docs/media/render/``:
``<model>.png``, ``<model>_studio.png``, ``<model>.mp4``, ``<model>.gif``
(<= 6 MB), ``<model>.webp``, ``crow_sequence.png``, ``studio_group.png``,
``hero.png`` (= the group shot) and ``hero.gif`` (2x2 montage of the clips).
Work files go to ``--work`` (default ``<cache>/render``), never into the
repository.

Blender is looked up in this order: ``--blender``, ``$BLENDER``, the cache
(``<cache>/blender/*/blender[.exe]``), the usual install folders
(``C:\\Program Files\\Blender Foundation\\Blender*``, newest first;
``/Applications/Blender.app``; ``/usr/bin``, ``/snap/bin``), then ``PATH``.
Assets must have been fetched with ``python tools/fetch_assets.py``.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))

from fetch_assets import default_cache  # noqa: E402

#: Per model: the flights to export (name -> challenge, seconds) and the
#: renders. Times are flight seconds. ``clip``: nature clip (slow motion
#: factor, resolution); ``still``: nature still at ``time`` (the nearest
#: wings-spread instant unless ``exact``); ``studio``: studio still.
SHOTS = {
    "hummingbird": dict(
        flights={"tour": ("tour", 7.0)},
        clip=dict(flight="tour", scene="garden", start=1.2, seconds=2.0, slowmo=2.5,
                  res="1280x720"),
        still=dict(flight="tour", scene="garden", start=1.2, seconds=2.0, time=2.2),
        studio=dict(flight="tour", start=1.0, seconds=2.5, time=2.2)),
    "dragonfly": dict(
        flights={"tour": ("tour", 7.0)},
        clip=dict(flight="tour", scene="pond", start=1.0, seconds=2.5, slowmo=2.0,
                  res="1280x720"),
        still=dict(flight="tour", scene="pond", start=1.0, seconds=2.5, time=2.0),
        studio=dict(flight="tour", start=1.0, seconds=2.5, time=2.2)),
    "crow": dict(
        flights={"agility": ("agility", 6.0), "free": ("free", 4.0)},
        clip=dict(flight="agility", scene="meadow", start=0.5, seconds=4.0, slowmo=1.0,
                  res="960x540", shutter=0.2),
        # mid-downstroke, banked towards the camera: the top of the spread
        # wings, the fingers and the tail fan read against the hills
        still=dict(flight="agility", scene="meadow", start=0.5, seconds=5.0, time=1.875,
                   exact=True, camera="azimuth=70,elevation=-6,distance=2.4,look_sigma=0.05"),
        # level mid-downstroke seen from behind and above: the span across
        # the frame, the whole planform, sharp (no motion blur)
        studio=dict(flight="free", start=1.0, seconds=2.5, time=2.0875, exact=True,
                    camera="azimuth=160,elevation=40,distance=3.7,orbit=0,look_sigma=0.05", shutter=0),
        # through a banked turn: upstroke tuck and spread downstroke both show
        sequence=dict(flight="agility", scene="meadow", start=1.62, seconds=0.48, n=5)),
    "swift": dict(
        flights={"agility": ("agility", 6.0), "free": ("free", 4.0)},
        clip=dict(flight="agility", scene="hills", start=0.5, seconds=4.0, slowmo=1.0,
                  res="960x540", shutter=0.2),
        # mid-downstroke in the slalom, banked towards the camera, tail fanned 1.8
        still=dict(flight="agility", scene="hills", start=0.5, seconds=5.0, time=1.465,
                   exact=True, camera="azimuth=70,elevation=-6,distance=1.5,look_sigma=0.05"),
        studio=dict(flight="free", start=1.0, seconds=2.5, time=2.4,
                    camera="azimuth=160,elevation=40,distance=2.1,orbit=0,look_sigma=0.05", shutter=0),
        sequence=dict(flight="agility", scene="hills", start=1.30, seconds=0.384, n=5)),
}

#: Studio group shot: the crow (main, posed at ``time``) and the others
#: frozen at a wings-spread instant of their own flights, placed in the
#: crow's heading frame (fwd, left, up in metres; yaw in degrees). The small
#: models are scaled up (6th number; then roll and an extra key-light gain) so they read next to the crow: the
#: group shot is NOT to scale (say so wherever it is shown).
GROUP = dict(
    main=("crow", "agility"), start=0.5, seconds=5.0, time=1.875,
    camera="azimuth=60,elevation=12,distance=4.0,fstop=32,orbit=0,look_z=-0.1,look_sigma=0.05",
    extras=[("swift", "agility", 1.465, 0.49, -0.05, 0.12, 0, 1.5),
            ("dragonfly", "tour", 2.37, -0.40, 0.75, 0.05, 10, 1.8, 0, 1.5),
            ("hummingbird", "tour", 2.21, 0.45, 0.45, -0.22, 25, 2.6)])
MEDIA = REPO / "docs" / "media" / "render"
GIF_MAX = 6_000_000


def find_blender(arg: str | None, cache: Path) -> Path:
    cands = []
    if arg:
        cands.append(Path(arg))
    if os.environ.get("BLENDER"):
        cands.append(Path(os.environ["BLENDER"]))
    for exe in ("blender.exe", "blender"):
        cands += sorted((cache / "blender").glob(f"*/{exe}"), reverse=True)
    # Common install locations (newest version first).
    for root in (os.environ.get("ProgramFiles", r"C:\Program Files"),
                 os.environ.get("ProgramW6432", r"C:\Program Files")):
        cands += sorted(Path(root, "Blender Foundation").glob("Blender*/blender.exe"),
                        key=lambda p: [int(x) for x in "".join(
                            c if c.isdigit() else " " for c in p.parent.name).split()] or [0],
                        reverse=True)
    cands += [Path("/Applications/Blender.app/Contents/MacOS/Blender"),
              Path("/usr/bin/blender"), Path("/snap/bin/blender")]
    which = shutil.which("blender")
    if which:
        cands.append(Path(which))
    for c in cands:
        if c.is_file():
            return c
    sys.exit("render_all.py: ERROR: Blender not found. Install Blender 4.2 or newer (portable "
             "ZIP from https://www.blender.org/download/), then pass --blender PATH, set "
             "$BLENDER, or unpack it under " + str(cache / "blender") + ". See docs/rendering.md.")


def run(cmd, log: Path):
    print("$", " ".join(str(c) for c in cmd), flush=True)
    with open(log, "a", encoding="utf-8") as f:
        p = subprocess.run([str(c) for c in cmd], stdout=f, stderr=subprocess.STDOUT)
    if p.returncode:
        tail = log.read_text(encoding="utf-8", errors="replace")[-3000:]
        sys.exit(f"command failed (exit {p.returncode}); end of {log}:\n{tail}")


def frames(folder: Path):
    from PIL import Image
    return [np.asarray(Image.open(p).convert("RGB")) for p in sorted(folder.glob("f_*.png"))]


def resize(img, width):
    from PIL import Image
    im = Image.fromarray(img)
    h = int(round(im.height * width / im.width)) // 2 * 2
    return np.asarray(im.resize((width, h), Image.LANCZOS))


def make_media(work: Path, names, fps: float):
    from ornizoo.showcase import save_gif, save_webp
    from PIL import Image
    MEDIA.mkdir(parents=True, exist_ok=True)
    clips = {}
    for name in names:
        d = work / name
        for sub, dest in (("still", f"{name}.png"), ("studio", f"{name}_studio.png"),
                          ("sequence", f"{name}_sequence.png")):
            src = d / sub / ("sequence.png" if sub == "sequence" else "still.png")
            if src.exists():
                shutil.copyfile(src, MEDIA / dest)
        if (d / "clip" / "clip.mp4").exists():
            shutil.copyfile(d / "clip" / "clip.mp4", MEDIA / f"{name}.mp4")
        # GIF/WebP only from a finished clip (its MP4 exists), not a partial one.
        fr = frames(d / "clip" / "frames") if (d / "clip" / "clip.mp4").exists() else []
        if fr:
            small = [resize(f, 720) for f in fr]
            clips[name] = small
            save_gif(small, MEDIA / f"{name}.gif", fps, max_bytes=GIF_MAX, focus=True)
            save_webp(small, MEDIA / f"{name}.webp", fps)
    group = work / "group" / "still.png"
    if group.exists():
        shutil.copyfile(group, MEDIA / "studio_group.png")
        shutil.copyfile(group, MEDIA / "hero.png")
    order = [n for n in ("crow", "swift", "dragonfly", "hummingbird") if n in clips]
    if len(order) == 4:
        n = min(len(clips[k]) for k in order)
        tiles = {k: [resize(f, 400) for f in clips[k][:n]] for k in order}
        montage = [np.concatenate([np.concatenate([tiles[a][i], tiles[b][i]], 1)
                                   for a, b in (order[:2], order[2:])], 0) for i in range(n)]
        save_gif(montage, MEDIA / "hero.gif", fps, max_bytes=GIF_MAX)
    for p in sorted(MEDIA.iterdir()):
        print(f"{p.stat().st_size / 1e6:7.2f} MB  {p}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--blender", default=None)
    ap.add_argument("--only", action="append", default=[],
                    help="model name, or 'group' (repeatable)")
    ap.add_argument("--work", type=Path, default=None)
    ap.add_argument("--skip-clips", action="store_true")
    ap.add_argument("--skip-stills", action="store_true")
    ap.add_argument("--skip-export", action="store_true", help="reuse exported flights")
    ap.add_argument("--kinds", default="clip,still,studio,sequence,group",
                    help="what to render (comma list), e.g. still,studio,group for stills only")
    ap.add_argument("--media-only", action="store_true")
    ap.add_argument("--fps", type=float, default=30.0)
    args = ap.parse_args(argv)

    cache = default_cache()
    work = args.work or cache / "render"
    names = [n for n in (args.only or list(SHOTS) + ["group"]) if n != "group"]
    kinds = set(args.kinds.split(","))
    do_group = (not args.only or "group" in args.only) and "group" in kinds
    if not args.media_only:
        blender = find_blender(args.blender, cache)
        script = REPO / "tools" / "blender" / "render_flight.py"
        # --python-exit-code: a Python error in the script fails the run
        bl = [blender, "-b", "--factory-startup", "--python-exit-code", "1", "-P", script, "--"]

        def flight(model, fname):
            return work / model / f"{fname}.npz"

        export_names = set(names) | ({"crow"} | {e[0] for e in GROUP["extras"]}
                                     if do_group else set())
        for name in sorted(export_names):
            d = work / name
            d.mkdir(parents=True, exist_ok=True)
            for fname, (challenge, secs) in SHOTS[name]["flights"].items():
                if args.skip_export and flight(name, fname).exists():
                    continue
                run([sys.executable, "-m", "ornizoo.export", REPO / "models" / name,
                     "--challenge", challenge, "--seconds", secs, "--fps", args.fps,
                     "--subframes", 16, "--out", flight(name, fname)], d / "log.txt")
        for name in names:
            shot, d = SHOTS[name], work / name
            log = d / "log.txt"

            def job(spec, scene, *extra):
                return bl + ["--flight", flight(name, spec["flight"]), "--scene", scene,
                             "--start", spec["start"], "--seconds", spec["seconds"], *extra]
            if not args.skip_clips and "clip" in kinds:
                c = shot["clip"]
                run(job(c, c["scene"], "--out", d / "clip", "--slowmo", c["slowmo"],
                        "--res", c["res"], *(["--shutter", c["shutter"]] if "shutter" in c else [])), log)
            if not args.skip_stills:
                for key, scene in (("still", shot["still"]["scene"]), ("studio", "studio")):
                    if key not in kinds:
                        continue
                    s = shot[key]
                    run(job(s, scene, "--out", d / key, "--still", "1920x1080",
                            "--still-time", s["time"],
                            *(["--exact-time"] if s.get("exact") else []),
                            *(["--camera", s["camera"]] if s.get("camera") else []),
                            *(["--shutter", s["shutter"]] if "shutter" in s else [])), log)
                if shot.get("sequence") and "sequence" in kinds:
                    q = shot["sequence"]
                    run(job(q, q["scene"], "--sequence", q["n"], "--res", "1920x1080",
                            "--out", d / "sequence"), log)
            info = d / "clip" / "render_info.json"
            if info.exists():
                print(name, json.loads(info.read_text())["seconds_per_frame"], "s/frame")
        if do_group and not args.skip_stills:
            g = GROUP
            d = work / "group"
            d.mkdir(parents=True, exist_ok=True)
            cmd = bl + ["--flight", flight(*g["main"]), "--scene", "studio",
                        "--start", g["start"], "--seconds", g["seconds"], "--out", d,
                        "--still", "1920x1080", "--still-time", g["time"], "--exact-time",
                        "--shutter", 0, "--camera", g["camera"]]
            for model, fname, *nums in g["extras"]:
                cmd += ["--extra", ":".join([str(flight(model, fname))] + [str(x) for x in nums])]
            run(cmd, d / "log.txt")
    make_media(work, names, args.fps)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
