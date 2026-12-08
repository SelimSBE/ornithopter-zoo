import math
"""Procedural visual models (ornizoo.visuals) and the ``visual:`` block."""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from ornizoo.spec import VISUAL_STYLES
import yaml

from ornizoo import visuals
from ornizoo.sim import Simulation, build_model
from ornizoo.spec import ModelSpec, SpecError

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
STARTERS = ("hummingbird", "dragonfly", "crow")


def template_data(**visual) -> dict:
    data = yaml.safe_load((MODELS / "_template" / "model.yaml").read_text(encoding="utf-8"))
    if visual:
        data["visual"] = visual
    return data


def spec_with(style: str | None = None, folder: Path | None = None, **visual) -> ModelSpec:
    if style is not None:
        visual["style"] = style
    return ModelSpec.from_dict(template_data(**visual), folder)


@pytest.mark.parametrize("name", STARTERS + ("_template",))
def test_starter_models_compile_with_their_look(name):
    spec = ModelSpec.from_yaml(MODELS / name)
    expected = {"hummingbird": "bionic_hummingbird", "dragonfly": "bionic_dragonfly",
                "crow": "bionic_bird",
                "_template": "generic"}[name]
    assert visuals.style_of(spec) == expected
    model = build_model(spec)
    hull = model.geom("hull")
    assert hull.contype[0] == 1 and hull.conaffinity[0] == 1 and hull.group[0] == 3
    body = model.body("fuselage").id
    meshes = 0
    for g in range(model.ngeom):
        if g == hull.id or model.geom_bodyid[g] == 0:      # the hull, the ground
            continue
        assert model.geom_contype[g] == 0 and model.geom_conaffinity[g] == 0
        meshes += model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH
        if model.geom_bodyid[g] == body:
            assert model.geom_group[g] == 1
    assert meshes >= 2 * len(spec.wings) + 1


@pytest.mark.parametrize("style", list(VISUAL_STYLES))
def test_every_style_fits_any_model(style):
    """A style is drawn from the model's own dimensions: any model compiles."""
    build_model(spec_with(style))
    data = template_data(style=style)
    data["wings"].append(dict(data["wings"][0], root=[-0.02, 0.006, 0.02]))
    build_model(ModelSpec.from_dict(data))


def test_visuals_are_purely_cosmetic():
    """The look changes nothing in the simulation: same mass, inertia and
    trajectory whatever the style, colours or proportions."""
    runs = []
    for visual in ({}, {"style": "bird", "proportions": {"girth": 2.0, "tail": 3.0}},
                   {"style": "dragonfly", "colors": {"body": "#ff0000"}}):
        sim = Simulation(spec_with(**visual))
        sim.reset(pos=(0, 0, 5))
        for _ in range(40):
            sim.step()
        fuselage = sim.model.body("fuselage")      # (mocap wing bodies have no dynamics)
        runs.append((fuselage.mass.copy(), fuselage.inertia.copy(), fuselage.ipos.copy(),
                     sim.data.qpos.copy(), sim.data.qvel.copy(), sim.energy_used))
    for other in runs[1:]:
        for a, b in zip(runs[0], other):
            np.testing.assert_array_equal(a, b)


def test_visual_block_parsing(tmp_path):
    spec = spec_with("bird", colors={"body": "#102030", "wing": [0.1, 0.2, 0.3, 0.5]},
                     proportions={"head": 1.2, "posture_deg": 10})
    assert spec.visual.color("body") == pytest.approx((16 / 255, 32 / 255, 48 / 255, 1.0))
    assert spec.visual.color("wing") == (0.1, 0.2, 0.3, 0.5)
    assert spec.visual.proportion("head") == 1.2
    assert spec.visual.proportion("tail", 1.0) == 1.0
    assert spec_with().visual.style == "generic"
    for bad in ({"style": "bird", "colour": {}},                 # typo: unknown key
                {"colors": {"body": "red"}},
                {"colors": {"body": [1.2, 0, 0]}},
                {"colors": {"fur": "#000000"}},
                {"proportions": {"head": 10}},
                {"proportions": {"posture_deg": 120}},
                {"proportions": {"feathers": 2}},
                {"accent": "glow"},
                {"proportions": {"feathers": 7.5}},
                {"proportions": {"feather_width": 5}},
                {"body_mesh": "missing.obj"},
                {"body_mesh": {"file": "body.png"}}):
        with pytest.raises(SpecError):
            ModelSpec.from_dict(template_data(**bad), tmp_path)


def test_unknown_style_warns_and_draws_generic():
    with pytest.warns(UserWarning, match="style"):
        spec = spec_with("pterodactyl")
    assert visuals.style_of(spec) == "generic"
    build_model(spec)


def test_user_mesh_files(tmp_path):
    """A model may bring its own meshes instead of the procedural ones."""
    (tmp_path / "body.obj").write_text(
        "v 0 0 0\nv 0.04 0 0\nv 0 0.01 0\nv 0 0 0.01\nf 1 3 2\nf 1 2 4\nf 1 4 3\nf 2 3 4\n")
    (tmp_path / "wing.obj").write_text(
        "v 0 0 0\nv 0.01 0.07 0\nv -0.03 0.07 0\nv 0 0.01 0.001\n"
        "f 1 2 3\nf 1 3 4\nf 1 4 2\nf 2 4 3\n")
    spec = spec_with("generic", folder=tmp_path,
                     body_mesh={"file": "body.obj", "scale": 2.0, "euler_deg": [0, 0, 90]},
                     wing_mesh={"file": "wing.obj", "color": "#80808080"})
    model = build_model(spec)
    assert model.nmesh >= 3                                 # body, left and right wing
    Simulation(spec).step()


def test_debug_colors():
    sim = Simulation(ModelSpec.from_yaml(MODELS / "crow"))
    visuals.debug_colors(sim.model)
    for i in range(2):
        body = sim.model.body(f"wing{i}").id
        geoms = [g for g in range(sim.model.ngeom) if sim.model.geom_bodyid[g] == body]
        assert geoms and all(sim.model.geom_matid[g] == -1 for g in geoms)
        expected = (0.2, 0.6, 0.9) if i == 0 else (0.9, 0.3, 0.3)
        np.testing.assert_allclose(sim.model.geom_rgba[geoms[0], :3], expected, atol=1e-6)


def test_right_wing_is_the_mirror_of_the_left():
    """The right wing's frame has z pointing down, so its mesh is the left
    one reflected in z: both wings show their upper surface on top."""
    vis = visuals.build(ModelSpec.from_yaml(MODELS / "crow"))
    left = [k for k in vis.files if k.startswith("viz_wing0l_")][0]
    right = left.replace("wing0l_", "wing0r_")

    def verts(name):
        data = vis.files[name]
        nv = np.frombuffer(data[:16], "<i4")[0]
        return np.frombuffer(data[16:16 + 12 * nv], "<f4").reshape(-1, 3)

    np.testing.assert_allclose(verts(right), verts(left) * [1, 1, -1])


@pytest.mark.parametrize("count", [7, 8, 9])
def test_bionic_bird_shingled_feathers(count):
    """bionic_bird: ``feathers`` broad blades per wing, split into arm
    (secondaries) and hand (primaries) groups, each a separate record,
    stacked so every feather lies above its more distal neighbour; the
    tips reach the simulated span; a shingled tail and a solid leading panel."""
    spec = spec_with("bionic_bird", proportions={"feathers": count, "tail_feathers": 5})
    kit = visuals.Kit(spec, "bionic_bird")
    visuals.BODIES["bionic_bird"](kit)
    wing = spec.wings[0]
    visuals._shingle_wing(kit, wing, 0, feathers=count)
    flight = [f for f in kit.feathers if f["group"] in ("arm", "hand")]
    assert len(flight) == count
    assert {f["group"] for f in flight} == {"arm", "hand"}
    assert all(f["root"][2] == f["tip"][2] == f["z"] for f in flight)   # flat, stacked
    assert max(f["tip"][1] for f in flight) == pytest.approx(wing.span, rel=0.03)
    # Stacking: each feather above its more distal neighbour, by a small
    # step (layers stay attached), and every quill starts at the arm.
    stack = [f["z"] for f in flight]
    assert all(0 < s0 - s1 < 0.01 * wing.chord for s0, s1 in zip(stack, stack[1:]))
    # One solid leading panel encloses every feather root (above and below
    # it, around it in x): the feathers grow out from under the panel.
    panel = np.vstack([v for part in ("wing0", "hand0") if (part, "panel") in kit.parts
                       for v in kit.parts[(part, "panel")]._v])
    if wing.wrist is not None:      # the folding hand carries the primaries
        y_w = wing.wrist * wing.span
        assert {f["part"] for f in flight if f["group"] == "hand"} == {"hand0"}
        assert kit.wrists[0] == pytest.approx(y_w)
    for f in flight:
        x, y, z = f["root"]
        near = panel[np.abs(panel[:, 1] - y) < 0.02 * wing.span]
        assert near[:, 0].min() < x < near[:, 0].max()
        assert near[:, 2].min() < z < near[:, 2].max()
    assert panel[:, 2].max() - min(stack) < 0.15 * wing.chord          # a slim shell
    # The panel carries the leading edge to the tip: no blade lies ahead of it.
    assert panel[:, 1].max() > 0.95 * wing.span
    blades = np.vstack([v for part in ("wing0", "hand0") if (part, "blade") in kit.parts
                        for v in kit.parts[(part, "blade")]._v])
    for y0 in np.linspace(0.05, 0.95, 19) * wing.span:
        b = blades[np.abs(blades[:, 1] - y0) < 0.01 * wing.span]
        pn = panel[np.abs(panel[:, 1] - y0) < 0.02 * wing.span]
        if len(b):
            assert b[:, 0].max() <= pn[:, 0].max() + 1e-4
    assert not [f for f in kit.feathers if f["group"] == "covert"]
    assert len([f for f in kit.feathers if f["group"] == "tail"]) == 5
    build_model(spec)                                    # compiles


@pytest.mark.parametrize("style", ["bionic_bird", "bionic_hummingbird", "bionic_dragonfly"])
def test_bionic_faces_are_minimal(style):
    """Bionic styles draw no eyes or other face details: the head is part
    of the shell (only the silhouette suggests a beak, bill or eyes)."""
    vis = visuals.build(spec_with(style))
    assert 'eye"' not in vis.body and 'glow"' not in vis.body


@pytest.mark.parametrize("accent", ["stripe", "feather", "none"])
def test_bionic_bird_accent_styles(accent):
    """``visual.accent`` picks thin stripes, whole accent feathers or none;
    the crow defaults to stripes."""
    spec = spec_with("bionic_bird", accent=accent)
    assert spec.visual.accent == accent
    build_model(spec)
    assert ModelSpec.from_yaml(MODELS / "crow").visual.accent == "stripe"


def test_bionic_swift_style():
    """bionic_swift: slim shell, solid panel plus ribbed skin, a forked
    tail; the swift's wrist makes the hand a separate folding part and its
    fanning tail separate feather parts."""
    spec = ModelSpec.from_yaml(ROOT / "models" / "swift")
    assert spec.visual.style == "bionic_swift"
    vis = visuals.build(spec)
    assert all(vis.hands) and len(vis.hands) == 2
    assert vis.wrist[0] == pytest.approx(spec.wings[0].wrist * spec.wings[0].span)
    assert len(vis.tail) == 6 and len(vis.tail_angle) == 6
    tails = sorted(vis.tail_angle)
    assert tails[0] < 0 < tails[-1]
    build_model(spec)


@pytest.mark.parametrize("model", ["crow", "swift"])
def test_moving_parts_follow_the_simulation(model):
    """The hand mocap body sits at the simulated wrist and points along the
    simulated hand span; the tail feathers spread with tail_fan."""
    spec = ModelSpec.from_yaml(ROOT / "models" / model)
    sim = Simulation(spec)
    for _ in range(20):
        sim.step()
    # Force a fold and a tail spread through the snapshot the viewer reads.
    geo = dict(sim._geo_last)
    span = geo["span"][0]
    chord = sim._frames[1][0]
    k = np.cross(chord, span)
    a = math.radians(40.0)
    geo["hand_span"] = geo["hand_span"].copy()
    geo["hand_span"][0] = math.cos(a) * span + math.sin(a) * np.cross(k / np.linalg.norm(k), span)
    sim._geo_last = geo
    sim._tail_fan = spec.tail.fan_max
    sim.update_visuals()
    d, m = sim.data, sim.model
    R = d.xmat[sim.body_id].reshape(3, 3)
    hb = m.body("hand0").id
    vis = visuals.build(spec)
    wrist = d.qpos[:3] + R @ (sim.kin.root[0] + vis.wrist[0] * span)
    assert np.allclose(d.xpos[hb], wrist, atol=1e-9)
    hand_y = d.xmat[hb].reshape(3, 3)[:, 1]
    assert np.allclose(hand_y, R @ geo["hand_span"][0], atol=1e-6)
    # Outer tail feather swung out by angle * (fan - 1).
    k_out = int(np.argmax(vis.tail_angle))
    tb = m.body(f"tail{k_out}").id
    Rt = R.T @ d.xmat[tb].reshape(3, 3)
    yaw = math.atan2(Rt[1, 0], Rt[0, 0])
    assert yaw == pytest.approx(-vis.tail_angle[k_out] * (spec.tail.fan_max - 1), abs=1e-6)
