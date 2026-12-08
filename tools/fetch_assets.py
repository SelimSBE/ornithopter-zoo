"""Download the Blender-side assets of the realistic renders (Poly Haven, CC0).

    python tools/fetch_assets.py                 # everything in tools/assets_manifest.json
    python tools/fetch_assets.py --only shrub_01 --only autumn_field_puresky
    python tools/fetch_assets.py --check         # verify the cache, download nothing

The assets go to a cache OUTSIDE the repository (they never enter it):
``$ORNIZOO_CACHE/assets`` if that variable is set, else
``$XDG_CACHE_HOME/ornithopter-zoo/assets``, else ``~/.cache/ornithopter-zoo/assets``
(``--cache DIR`` overrides all of these). Layout::

    <cache>/assets/<id>/<id>_1k.blend + textures/...   (models, relative paths kept)
    <cache>/assets/<id>/<id>_2k.exr                    (skies)
    <cache>/assets/credits.json                        (id, name, authors, licence, page)

File URLs, sizes and MD5 checksums come from the official Poly Haven API
(``https://api.polyhaven.com/files/<id>``); only files on ``dl.polyhaven.org``
are accepted. A file already in the cache with the right size and MD5 is not
downloaded again, so the script is idempotent and safe to re-run. Standard
library only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import urllib.parse
import urllib.request
from pathlib import Path

MANIFEST = Path(__file__).with_name("assets_manifest.json")
USER_AGENT = "ornithopter-zoo-asset-fetch/1.0"
ALLOWED_HOSTS = {"dl.polyhaven.org"}


def default_cache() -> Path:
    """The cache root (``assets/`` and ``blender/`` live below it)."""
    if os.environ.get("ORNIZOO_CACHE"):
        return Path(os.environ["ORNIZOO_CACHE"]).expanduser()
    if os.environ.get("XDG_CACHE_HOME"):
        return Path(os.environ["XDG_CACHE_HOME"]).expanduser() / "ornithopter-zoo"
    return Path.home() / ".cache" / "ornithopter-zoo"


def _get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return resp.read()


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _safe_rel(rel: str) -> Path:
    """A relative path from the API, refused if it could leave the asset folder."""
    p = Path(rel)
    if p.is_absolute() or ".." in p.parts or not rel.strip():
        raise ValueError(f"unsafe path in API response: {rel!r}")
    return p


def file_list(asset: dict, api: dict) -> list[tuple[Path, dict]]:
    """(relative path, {url, md5, size}) of every file of ``asset``."""
    res, fmt = asset["resolution"], asset["format"]
    if asset["type"] == "hdri":
        entry = api["hdri"][res][fmt]
        name = Path(urllib.parse.urlparse(entry["url"]).path).name
        return [(_safe_rel(name), entry)]
    entry = api["blend"][res]["blend"]
    name = Path(urllib.parse.urlparse(entry["url"]).path).name
    files = [(_safe_rel(name), entry)]
    for rel, inc in sorted(entry.get("include", {}).items()):
        files.append((_safe_rel(rel), inc))
    return files


def ok(path: Path, entry: dict) -> bool:
    return (path.is_file() and path.stat().st_size == entry.get("size", path.stat().st_size)
            and ("md5" not in entry or _md5(path) == entry["md5"]))


def fetch_file(path: Path, entry: dict) -> None:
    url = entry["url"]
    host = urllib.parse.urlparse(url).hostname
    if host not in ALLOWED_HOSTS:
        raise ValueError(f"refusing to download from {host!r} (only {sorted(ALLOWED_HOSTS)})")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    h = hashlib.md5()
    size = 0
    with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as out:
        for chunk in iter(lambda: resp.read(1 << 20), b""):
            out.write(chunk)
            h.update(chunk)
            size += len(chunk)
    if "size" in entry and size != entry["size"]:
        tmp.unlink(missing_ok=True)
        raise IOError(f"{path.name}: got {size} bytes, expected {entry['size']}")
    if "md5" in entry and h.hexdigest() != entry["md5"]:
        tmp.unlink(missing_ok=True)
        raise IOError(f"{path.name}: MD5 mismatch")
    os.replace(tmp, path)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cache", type=Path, default=None,
                    help="cache root (default: $ORNIZOO_CACHE or ~/.cache/ornithopter-zoo)")
    ap.add_argument("--only", action="append", default=[], help="asset id (repeatable)")
    ap.add_argument("--check", action="store_true", help="verify only, download nothing")
    ap.add_argument("--manifest", type=Path, default=MANIFEST)
    args = ap.parse_args(argv)

    root = (args.cache or default_cache()) / "assets"
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    assets = [a for a in manifest["assets"] if not args.only or a["id"] in args.only]
    unknown = set(args.only) - {a["id"] for a in manifest["assets"]}
    if unknown:
        print(f"unknown asset id(s): {sorted(unknown)}", file=sys.stderr)
        return 2

    credits, missing, total = [], 0, 0
    for asset in assets:
        aid = asset["id"]
        api = json.loads(_get(asset["api"].format(id=aid)))
        files = file_list(asset, api)
        folder = root / aid
        got = 0
        for rel, entry in files:
            path = folder / rel
            total += entry.get("size", 0)
            if ok(path, entry):
                continue
            if args.check:
                missing += 1
                print(f"  missing or bad: {aid}/{rel.as_posix()}")
                continue
            fetch_file(path, entry)
            got += 1
        size = sum(e.get("size", 0) for _, e in files)
        state = "checked" if args.check else (f"downloaded {got} file(s)" if got else "up to date")
        print(f"{aid:24s} {size / 1e6:7.1f} MB  {len(files):2d} file(s)  {state}")
        main_file = files[0][0].as_posix()
        credits.append({"id": aid, "name": asset["name"], "authors": asset["authors"],
                        "license": asset["license"], "page": asset["page"].format(id=aid),
                        "file": f"{aid}/{main_file}"})
    if not args.check:
        root.mkdir(parents=True, exist_ok=True)
        old = {}
        cpath = root / "credits.json"
        if cpath.exists():
            old = {c["id"]: c for c in json.loads(cpath.read_text(encoding="utf-8"))}
        old.update({c["id"]: c for c in credits})
        cpath.write_text(json.dumps(list(old.values()), indent=2) + "\n", encoding="utf-8")
    print(f"{len(assets)} asset(s), {total / 1e6:.1f} MB, cache {root}")
    if missing:
        print(f"{missing} file(s) missing: run without --check to download", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
