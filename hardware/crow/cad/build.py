"""Build every printed part of the crow and the full assembly.

    python -m hardware.crow.cad.build            # all parts + assembly
    python -m hardware.crow.cad.build yoke conrod   # only these parts

Writes
  hardware/crow/print/<part>.stl  (print orientation, on the bed; mirrored
                                   parts also <part>_R.stl)
  hardware/crow/step/<part>.step  (assembly position)
  hardware/crow/step/crow_assembly.step, print/crow_assembly.stl
  hardware/crow/data/printed_parts.json  (volume, mass, bbox, CG, checks)

Every exported mesh is checked for watertightness (each edge shared by
exactly two triangles after welding) and every print orientation for the
220 x 220 x 250 mm bed (straight or diagonal).
"""

from __future__ import annotations

import importlib
import json
import math
import struct
import sys
import time
from pathlib import Path

import numpy as np

from . import params as P
from ._kernel import load

bd = load()
from .parts import PART_MODULES  # noqa: E402
from .util import mirror_y  # noqa: E402
from .build_mass import LINE_W, mass_estimate, print_hours  # noqa: E402,F401

PRINT = P.HW / "print"
STEP = P.HW / "step"
DATA = P.HW / "data"


def load_part(name):
    return importlib.import_module(f"hardware.crow.cad.parts.{name}")


def mesh_bounds(shape, tol=0.05):
    """Tight (min, max) xyz of a shape from its tessellation (the B-rep
    bounding box of lofted B-spline surfaces is loose)."""
    verts, _ = shape.tessellate(tol)
    v = np.array([[p.X, p.Y, p.Z] for p in verts])
    return v.min(axis=0), v.max(axis=0)


def print_pose(shape, rot):
    s = shape
    if rot and any(rot):
        rx, ry, rz = rot
        s = bd.Rot(rx, ry, rz) * s
    lo, hi = mesh_bounds(s)
    return bd.Pos(-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, -lo[2]) * s


def fits_bed(dx, dy, dz):
    bx, by, bz = (b - 2 * P.BED_MARGIN for b in P.BED)
    a, b = sorted((dx, dy), reverse=True)
    if dz > bz:
        return False, "too tall"
    if a <= bx and b <= by:
        return True, "straight"
    # diagonal on a square bed: a rectangle a x b fits if (a + b)/sqrt(2) <= side
    if (a + b) / math.sqrt(2) <= min(bx, by):
        return True, "diagonal"
    return False, "too long"


def read_stl(path):
    data = Path(path).read_bytes()
    if data[:5] == b"solid" and b"facet" in data[:400]:
        tri = []
        for line in data.decode(errors="ignore").splitlines():
            line = line.strip()
            if line.startswith("vertex"):
                tri.append([float(v) for v in line.split()[1:4]])
        return np.array(tri).reshape(-1, 3, 3)
    n = struct.unpack("<I", data[80:84])[0]
    rec = np.frombuffer(data[84:84 + 50 * n], dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)),
                                                               ("a", "<u2")]))
    return rec["v"].astype(float)


def watertight(tris, tol=1e-4):
    """True if every edge is shared by exactly two triangles (after welding)."""
    v = tris.reshape(-1, 3)
    key = np.round(v / tol).astype(np.int64)
    _, idx = np.unique(key, axis=0, return_inverse=True)
    f = idx.reshape(-1, 3)
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]
    e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
    _, counts = np.unique(e, axis=0, return_counts=True)
    return bool(np.all(counts == 2)), int(len(f)), int(np.sum(counts != 2))


def instances(mod, shape):
    if hasattr(mod, "make_right") and not hasattr(mod, "placements"):
        return [shape, mod.make_right()]
    if hasattr(mod, "placements"):
        return [f(shape) for f in mod.placements()]
    out = [shape]
    if mod.META.get("mirrored"):
        out.append(mirror_y(shape))
    return out


def build(names=None, assembly=True, verbose=True):
    for d in (PRINT, STEP, DATA):
        d.mkdir(parents=True, exist_ok=True)
    names = names or PART_MODULES
    report = {}
    old = DATA / "printed_parts.json"
    if old.exists() and names != PART_MODULES:
        report = json.loads(old.read_text())
    all_shapes = []
    for name in names:
        t0 = time.time()
        mod = load_part(name)
        shape = mod.make()
        meta = dict(mod.META)
        if not shape.is_valid:
            shape = shape.fix()
        vol, area = shape.volume, shape.area
        blo, bhi = mesh_bounds(shape)
        cg = shape.center()
        posed = print_pose(shape, getattr(mod, "PRINT_ROT", None))
        plo, phi = mesh_bounds(posed)
        dims = tuple(float(v) for v in (phi - plo))
        ok, how = fits_bed(*dims)
        stl = PRINT / f"{name}.stl"
        bd.export_stl(posed, str(stl), tolerance=0.02, angular_tolerance=0.2)
        tight, n_tri, bad = watertight(read_stl(stl))
        right = None
        if hasattr(mod, "make_right"):
            # a right-hand part that is not the left's mirror image (staggered drive: the right
            # yoke); laid on the bed as the mirror of the left's print pose
            right = mod.make_right()
            posed_r = mirror_y(print_pose(mirror_y(right), getattr(mod, "PRINT_ROT", None)))
        elif meta.get("mirrored"):
            posed_r = mirror_y(posed)
        if meta.get("mirrored") or right is not None:
            bd.export_stl(posed_r, str(PRINT / f"{name}_R.stl"), tolerance=0.02,
                          angular_tolerance=0.2)
            tight_r, _, _ = watertight(read_stl(PRINT / f"{name}_R.stl"))
            tight = tight and tight_r
        bd.export_step(shape, str(STEP / f"{name}.step"))
        mass, v_ext = mass_estimate(meta, vol, area)
        hours, tclass = print_hours(meta, vol, area)
        mass_total = mass * meta["qty"]
        mass_r = None
        if right is not None:
            mass_r = mass_estimate(meta, right.volume, right.area)[0]
            mass_total = mass * (meta["qty"] - 1) + mass_r
        report[name] = {
            **{k: meta[k] for k in ("material", "layer", "walls", "infill", "supports", "qty",
                                    "mirrored", "notes")},
            "volume_mm3": round(vol, 1), "area_mm2": round(area, 1),
            "mass_g_each": round(mass, 2), "mass_g_total": round(mass_total, 2),
            **({"mass_g_right": round(mass_r, 2)} if mass_r is not None else {}),
            "print_h_each_est": round(hours, 2),
            "time_class": tclass,
            "bbox_assembly_mm": [round(float(v), 1) for v in (*blo, *bhi)],
            "cg_assembly_mm": [round(cg.X, 1), round(cg.Y, 1), round(cg.Z, 1)],
            "print_dims_mm": [round(d, 1) for d in dims],
            "fits_bed": ok, "bed_placement": how,
            "watertight": tight, "triangles": n_tri, "valid_brep": bool(shape.is_valid),
            "solids": len(shape.solids()), "per_set": meta.get("per_set", 1),
        }
        if verbose:
            r = report[name]
            print(f"{name:22s} {r['mass_g_each']:6.2f} g x{meta['qty']}  dims {r['print_dims_mm']}  "
                  f"bed {how:8s} watertight {tight}  valid {shape.is_valid}  solids {len(shape.solids())}  "
                  f"({time.time() - t0:.1f} s)")
        all_shapes.extend(instances(mod, shape))
    (DATA / "printed_parts.json").write_text(json.dumps(report, indent=1))
    if assembly and names == PART_MODULES:
        comp = bd.Compound(children=all_shapes)
        bd.export_step(comp, str(STEP / "crow_assembly.step"))
        bd.export_stl(comp, str(PRINT / "crow_assembly.stl"), tolerance=0.1, angular_tolerance=0.3)
        if verbose:
            print("assembly: printed parts only ->", STEP / "crow_assembly.step")
    return report


if __name__ == "__main__":
    build(sys.argv[1:] or None)
