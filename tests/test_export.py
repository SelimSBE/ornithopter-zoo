"""Flight export for the Blender renderer (no Blender needed)."""

from pathlib import Path

import numpy as np
import pytest

from ornizoo import export

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    out = tmp_path_factory.mktemp("export") / "flight.npz"
    meta = export.export_flight(ROOT / "models" / "crow", out, challenge="agility",
                                seconds=0.5, fps=20, subframes=4)
    return meta, out


def test_structure(exported):
    meta, out = exported
    meta2, a = export.load_flight(out)
    assert meta2 == meta
    assert meta["format"] == export.FORMAT
    assert meta["challenge"] == "agility" and "gates" in meta["context"]
    n, s = meta["n_frames"], meta["subframes"]
    assert n == 10 and s == 4
    K = n * s + 1
    P = len(meta["parts"])
    W = meta["n_wings"]
    assert meta["parts"][0] == "fuselage" and P == W + 1
    assert a["time"].shape == (K,)
    assert np.all(np.diff(a["time"]) > 0)
    assert a["body_pos"].shape == (K, 3) and a["body_quat"].shape == (K, 4)
    assert a["part_pos"].shape == (K, P, 3) and a["part_quat"].shape == (K, P, 4)
    for key in ("wing_fold_frac", "wing_valve_open", "wing_camber"):
        assert a[key].shape == (K, W)
    assert a["tail_fan"].shape == (K,)
    assert meta["meshes"], "no visual geometry exported"
    bodies = {m["body"] for m in meta["meshes"]}
    assert bodies == set(range(P)), "every part (fuselage and wings) has geometry"
    for k, m in enumerate(meta["meshes"]):
        v, f = a[f"mesh{k}_verts"], a[f"mesh{k}_faces"]
        assert v.ndim == 2 and v.shape[1] == 3 and len(v) > 0
        assert f.ndim == 2 and f.shape[1] == 3 and f.min() >= 0 and f.max() < len(v)
        assert a[f"mesh{k}_colors"].shape == (len(f), 3, 4)
        assert a[f"mesh{k}_uv"].shape == (len(f), 3, 2)
        assert np.all(np.isfinite(v)) and m["look"]


def test_transforms_finite(exported):
    _, out = exported
    _, a = export.load_flight(out)
    for key in ("body_pos", "body_quat", "part_pos", "part_quat", "track_pos"):
        assert np.all(np.isfinite(a[key])), key
    assert np.allclose(np.linalg.norm(a["part_quat"], axis=-1), 1.0, atol=1e-4)
    # Starts at the challenges' start point; consecutive quaternions continuous.
    assert np.allclose(a["body_pos"][0], (0.0, 0.0, 20.0), atol=1e-6)
    dots = np.sum(a["part_quat"][1:] * a["part_quat"][:-1], axis=-1)
    assert np.all(dots > 0)


def test_wing_state_adapter_defaults():
    class Bare:
        pass
    state, fan = export.wing_state(Bare(), 2)
    assert state.shape == (2, 3) and np.all(state == 0.0) and fan == 1.0
