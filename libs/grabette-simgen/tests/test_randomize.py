import dataclasses
import logging
from pathlib import Path

import mujoco
import numpy as np

import grabette_simgen
from grabette_simgen import names
from grabette_simgen.randomize import (
    apply_to_model,
    apply_to_spec,
    footprint_halfext,
    sample_randomization,
)
from grabette_simgen.sampling import SceneSample
from grabette_simgen.scene import build_scene
from grabette_simgen.spec import load_task

from test_scene import T_WORLD_L, DummyEmbodiment  # noqa: F401 (pytest rootdir-relative import)

RED_CUBE = Path(grabette_simgen.__file__).parent / "tasks" / "red_cube_green_tray"


def _spec():
    """The red-cube task with the procedural textures this module tests (the task itself
    uses the from_demos look since Task 11a: test_realism)."""
    spec = load_task(RED_CUBE)
    r = spec.environment.randomize
    r = r.model_copy(update={"textures": r.textures.model_copy(update={"table": "procedural", "floor": "procedural"})})
    return spec.model_copy(update={"environment": spec.environment.model_copy(update={"randomize": r})})


def _scene():
    return SceneSample(poses={"cube": (0.2, 0.0, 0.0), "tray": (0.2, 0.3, 0.4)},
                       start_T_L=np.eye(4), table_h0=0.2)


def _sample(seed, spec=None, scene=None):
    spec = spec or _spec()
    return sample_randomization(spec.environment.randomize, scene or _scene(), spec,
                                np.random.default_rng(seed))


def test_same_seed_same_sample():
    a, b = _sample(3), _sample(3)
    assert dataclasses.asdict(a).keys() == dataclasses.asdict(b).keys()
    assert repr(a) == repr(b)


def test_different_seed_differs():
    assert repr(_sample(1)) != repr(_sample(2))


def test_light_in_range():
    spec = _spec()
    lo, hi = spec.environment.randomize.lighting.intensity
    cone = np.deg2rad(spec.environment.randomize.lighting.dir_jitter_deg)
    for seed in range(100):
        r = _sample(seed, spec)
        assert lo <= r.light_intensity <= hi
        d = np.asarray(r.light_dir)
        assert abs(np.linalg.norm(d) - 1) < 1e-9
        assert np.arccos(np.clip(-d[2], -1, 1)) <= cone + 1e-9
        assert r.camera_jitter.shape == (3,)
        assert np.all(np.abs(r.camera_jitter) <= spec.environment.randomize.camera_jitter_m)
        for tex in (r.table_texture, r.floor_texture):
            assert tex["kind"] in ("flat", "checker", "noise")
            assert len(tex["rgb1"]) == len(tex["rgb2"]) == 3


def _dist_to_rect(p, cx, cy, yaw, hx, hy):
    c, s = np.cos(-yaw), np.sin(-yaw)
    dx, dy = p[0] - cx, p[1] - cy
    lx, ly = abs(c * dx - s * dy), abs(s * dx + c * dy)
    return float(np.hypot(max(lx - hx, 0), max(ly - hy, 0)))


def test_distractors_clear_objects():
    spec = _spec()
    scene = _scene()
    seen = 0
    for seed in range(200):
        r = _sample(seed, spec, scene)
        seen += len(r.distractors)
        assert len(r.distractors) + len(r.dropped) == r.n_requested
        for d in r.distractors:
            clear = d["size"] / 2 + 0.02
            for name in spec.environment.randomize.distractors.avoid:
                x, y, yaw = scene.poses[name]
                hx, hy = footprint_halfext(spec.objects[name])
                assert _dist_to_rect((d["x"], d["y"]), x, y, yaw, hx, hy) >= clear - 1e-9
            assert np.hypot(d["x"] - scene.start_T_L[0, 3], d["y"] - scene.start_T_L[1, 3]) >= clear
    assert seen > 100          # the test is not vacuous


def test_unplaceable_distractors_are_dropped():
    spec = _spec()
    cfg = spec.environment.randomize.model_copy(deep=True)
    cfg.distractors.count = (3, 3)
    cfg.distractors.size = (5.0, 5.0)     # larger than the table: never fits
    r = sample_randomization(cfg, _scene(), spec, np.random.default_rng(0))
    assert r.distractors == [] and len(r.dropped) == 3


def test_no_spawn_contact(tmp_path):
    spec = _spec()
    emb = DummyEmbodiment(tmp_path)
    scene = _scene()
    total = 0
    for seed in range(50):
        rand = _sample(seed, spec, scene)
        total += len(rand.distractors)
        model, idx = build_scene(spec, emb, scene, rand)
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        for c in data.contact[:data.ncon]:
            b1, b2 = model.geom_bodyid[c.geom1], model.geom_bodyid[c.geom2]
            names = {model.body(b1).name, model.body(b2).name}
            assert "simgen_table" in names or "world" in names, names
    assert total > 0


def test_camera_jitter_noop_without_camera(tmp_path, caplog):
    spec = _spec()
    model, _ = build_scene(spec, DummyEmbodiment(tmp_path), _scene(), None)
    rand = _sample(0, spec)
    with caplog.at_level(logging.DEBUG):
        apply_to_model(model, rand)             # no gripette_cam: must not raise
    assert names.WRIST_CAMERA in caplog.text


def test_apply_to_model_camera_light():
    xml = f"""<mujoco><visual><headlight diffuse="0.6 0.6 0.6" ambient="0.3 0.3 0.3"/></visual>
    <worldbody><light pos="0 0 3" dir="0 0 -1" directional="true"/>
    <body><camera name="{names.WRIST_CAMERA}" pos="0 0 0.1"/><geom size="0.01"/></body></worldbody></mujoco>"""
    model = mujoco.MjModel.from_xml_string(xml)
    spec = _spec()
    r = spec.environment.randomize          # the scene's own lights: no light rig (test_light_rig)
    cfg = r.model_copy(update={"lighting": r.lighting.model_copy(update={"rig": None})})
    rand = sample_randomization(cfg, _scene(), spec, np.random.default_rng(5))
    apply_to_model(model, rand)
    np.testing.assert_allclose(model.cam_pos[0], np.array([0, 0, 0.1]) + rand.camera_jitter)
    np.testing.assert_allclose(model.light_dir[0], rand.light_dir)
    np.testing.assert_allclose(model.vis.headlight.diffuse,
                               np.clip(0.6 * rand.light_intensity, 0, 1), atol=1e-6)


def test_textures_applied(tmp_path):
    spec = _spec()
    emb = DummyEmbodiment(tmp_path)
    rand = _sample(0, spec)
    model, _ = build_scene(spec, emb, _scene(), rand)
    gid = model.geom("simgen_tabletop").id
    assert model.geom_matid[gid] >= 0
    # floor of the dummy world is also retextured
    assert model.geom_matid[model.geom("floor").id] >= 0
    for seed in range(10):                       # every kind compiles
        build_scene(spec, emb, _scene(), _sample(seed, spec))


def test_apply_to_spec_distractor_bodies(tmp_path):
    spec = _spec()
    rand = _sample(1, spec)
    model, _ = build_scene(spec, DummyEmbodiment(tmp_path), _scene(), rand)
    for i in range(len(rand.distractors)):
        assert model.body(f"distractor_{i}").id > 0
    assert apply_to_spec is not None


def test_distractors_off_hand_path():
    """Task 11a fix round 1: every distractor clears the hand's way (start -> pick object ->
    place target chords) by its circumscribed radius + PATH_CLEARANCE."""
    from grabette_simgen.randomize import PATH_CLEARANCE, _dist_point_segment, _hand_path_xy
    spec, scene = _spec(), _scene()
    path = _hand_path_xy(spec, scene)
    assert len(path) == 3                       # start, cube (pick), tray (place)
    np.testing.assert_allclose(path[1], scene.poses["cube"][:2])
    np.testing.assert_allclose(path[2], scene.poses["tray"][:2])
    seen = 0
    for seed in range(200):
        for d in _sample(seed, spec, scene).distractors:
            seen += 1
            reach = d["size"] / 2 * np.sqrt(2)
            gap = min(_dist_point_segment(d["x"], d["y"], a, b) for a, b in zip(path, path[1:]))
            assert gap >= reach + PATH_CLEARANCE - 1e-9
    assert seen > 50
