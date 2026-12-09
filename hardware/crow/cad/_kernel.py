"""Import the CAD kernel (build123d on OpenCascade).

On Windows, a project living in a very deep folder can make the OCP wheel's
DLL paths longer than MAX_PATH ("DLL load failed ... file name or extension
too long"). If that happens we retry once through the 8.3 short name of the
site-packages folder, which keeps every path under the limit. Nothing is
changed on disk.
"""

from __future__ import annotations

import os
import sys


def _short(path: str) -> str:
    import ctypes
    buf = ctypes.create_unicode_buffer(1024)
    n = ctypes.windll.kernel32.GetShortPathNameW(path, buf, 1024)
    return buf.value if 0 < n < 1024 else path


def load():
    """Return the build123d module, or raise ImportError."""
    try:
        import build123d
        return build123d
    except ImportError as err:
        if os.name != "nt" or "DLL load failed" not in str(err):
            raise
    for mod in [m for m in sys.modules if m == "OCP" or m.startswith(("OCP.", "build123d"))]:
        del sys.modules[mod]
    import importlib.util
    spec = importlib.util.find_spec("OCP")
    if spec is None or not spec.submodule_search_locations:
        raise ImportError("OCP not installed")
    site = os.path.dirname(list(spec.submodule_search_locations)[0])
    sys.path.insert(0, _short(site))
    import build123d
    return build123d


def available() -> bool:
    try:
        load()
        return True
    except Exception:
        return False
