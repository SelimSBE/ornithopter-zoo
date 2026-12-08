"""Run the whole realistic-render pipeline: export, Blender, media.

    python tools/blender/render_all.py                    # every model -> docs/media/render/
    python tools/blender/render_all.py --only crow --skip-stills
    python tools/blender/render_all.py --media-only       # rebuild GIF/MP4/montages from renders

For each model in :data:`SHOTS`: export the flight (``python -m
ornizoo.export``), render the clip (EEVEE), the 1920x1080 hero still
(Cycles) and, for the crow, the stroboscopic sequence still, in Blender
(``tools/blender/render_flight.py``); then write ``<model>.png``,
``<model>.mp4``, ``<model>.gif`` (<= 6 MB) and the ``hero`` montages into
``docs/media/render/``. Work files go to ``--work`` (default
``<cache>/render``), never into the repository.

Blender is looked up in this order: ``--blender``, ``$BLENDER``, the cache
(``<cache>/blender/*/blender[.exe]``), ``PATH``. Assets must have been
fetched with ``python tools/fetch_assets.py``.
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

#: Per model: flight, scene, clip window (flight seconds), slow-motion
#: factor, still time, extra stills.
SHOTS = {
    "hummingbird": dict(challenge="tour", seconds=7.0, scene="garden", start=1.2, clip=2.0,
                        slowmo=2.5, still_time=2.2),
    "dragonfly": dict(challenge="tour", seconds=7.0, scene="pond", start=1.0, clip=2.5,
                      slowmo=2.0, still_time=2.0),
    "crow": dict(challenge="agility", seconds=6.0, scene="meadow", start=0.5, clip=5.0,
                 slowmo=1.0, still_time=2.5, sequence=dict(start=1.0, clip=2.6, n=8)),
}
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
    clips, stills = {}, {}
    for name in names:
        d = work / name
        if (d / "still" / "still.png").exists():
            shutil.copyfile(d / "still" / "still.png", MEDIA / f"{name}.png")
            stills[name] = np.asarray(Image.open(MEDIA / f"{name}.png").convert("RGB"))
        if (d / "clip" / "clip.mp4").exists():
            shutil.copyfile(d / "clip" / "clip.mp4", MEDIA / f"{name}.mp4")
        fr = frames(d / "clip" / "frames")
        if fr:
            small = [resize(f, 720) for f in fr]
            clips[name] = small
            save_gif(small, MEDIA / f"{name}.gif", fps, max_bytes=GIF_MAX, focus=True)
            save_webp(small, MEDIA / f"{name}.webp", fps)
        if (d / "sequence" / "sequence.png").exists():
            shutil.copyfile(d / "sequence" / "sequence.png", MEDIA / f"{name}_sequence.png")
    order = [n for n in ("hummingbird", "dragonfly", "crow") if n in stills]
    if order:
        panel = [resize(stills[n], 640) for n in order]
        Image.fromarray(np.concatenate(panel, 1)).save(MEDIA / "hero.png", optimize=True)
    order = [n for n in ("hummingbird", "dragonfly", "crow") if n in clips]
    if order:
        n = min(len(clips[k]) for k in order)
        panels = [[resize(f, 400) for f in clips[k][:n]] for k in order]
        montage = [np.concatenate([p[i] for p in panels], 1) for i in range(n)]
        save_gif(montage, MEDIA / "hero.gif", fps, max_bytes=GIF_MAX)
    for p in sorted(MEDIA.iterdir()):
        print(f"{p.stat().st_size / 1e6:7.2f} MB  {p}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--blender", default=None)
    ap.add_argument("--only", action="append", default=[])
    ap.add_argument("--work", type=Path, default=None)
    ap.add_argument("--skip-clips", action="store_true")
    ap.add_argument("--skip-stills", action="store_true")
    ap.add_argument("--media-only", action="store_true")
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--res", default="1280x720")
    args = ap.parse_args(argv)

    cache = default_cache()
    work = args.work or cache / "render"
    names = args.only or list(SHOTS)
    if not args.media_only:
        blender = find_blender(args.blender, cache)
        script = REPO / "tools" / "blender" / "render_flight.py"
        for name in names:
            shot = SHOTS[name]
            d = work / name
            d.mkdir(parents=True, exist_ok=True)
            log = d / "log.txt"
            flight = d / "flight.npz"
            run([sys.executable, "-m", "ornizoo.export", REPO / "models" / name,
                 "--challenge", shot["challenge"], "--seconds", shot["seconds"],
                 "--fps", args.fps, "--subframes", 16, "--out", flight], log)
            base = [blender, "-b", "--factory-startup", "-P", script, "--", "--flight", flight,
                    "--scene", shot["scene"], "--start", shot["start"],
                    "--seconds", shot["clip"]]
            if not args.skip_clips:
                run(base + ["--out", d / "clip", "--slowmo", shot["slowmo"], "--res", args.res],
                    log)
            if not args.skip_stills:
                run(base + ["--out", d / "still", "--still", "1920x1080",
                            "--still-time", shot["still_time"]], log)
                seq = shot.get("sequence")
                if seq:
                    run([blender, "-b", "--factory-startup", "-P", script, "--", "--flight",
                         flight, "--scene", shot["scene"], "--start", seq["start"],
                         "--seconds", seq["clip"], "--sequence", seq["n"], "--res", "1920x1080",
                         "--out", d / "sequence"], log)
            info = d / "clip" / "render_info.json"
            if info.exists():
                print(name, json.loads(info.read_text())["seconds_per_frame"], "s/frame")
    make_media(work, names, args.fps)
    if "crow" in names and (MEDIA / "crow_sequence.png").exists():
        print("sequence still:", MEDIA / "crow_sequence.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
