"""Per-unit cam0 (RPi wrist camera) mount rotation and camera-pose noise (Task 10a-mount)."""
import json
import logging
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

import grabette_simgen  # noqa: E402
from grabette_simgen import rig as rigmod  # noqa: E402
from grabette_simgen.frames import apply_cam0_mount  # noqa: E402
from grabette_simgen.localize import wrist_camera_in_root  # noqa: E402
from grabette_simgen.rig import default_rig, rig_for_dataset, rig_from_meta  # noqa: E402

RED_CUBE = Path(grabette_simgen.__file__).parent / "tasks" / "red_cube_green_tray"
GEMINI_META = {"device_id": "grabette-14aafbf5", "depth_camera": {"model": "gemini305"}}
# Task 10a-cam0 values (brief, verbatim): rotvec deg in the nominal cam0 optical frame
MOUNTS = {"grabette-14aafbf5": (-0.47, -2.07, -0.75), "grabette-35ed8c08": (-3.99, -0.06, -1.03)}
F = np.diag([1.0, -1.0, -1.0])            # MuJoCo camera axes <-> optical frame


def _rot(rotvec_deg) -> np.ndarray:
    return Rotation.from_rotvec(np.radians(rotvec_deg)).as_matrix()


def _looks() -> dict:
    """The task's from_demos look catalog (Task 11a), which its randomization needs."""
    from grabette_simgen.grounding import load_grounding
    from grabette_simgen.spec import load_task
    return load_grounding(RED_CUBE, load_task(RED_CUBE), pool=False).realism


# --- asset / rig ---------------------------------------------------------------------

def test_mount_asset():
    d = json.loads(rigmod.CAM0_MOUNTS.read_text())
    assert "R_root_cam_true = R_root_cam_nominal @ Rot(rotvec)" in d["_doc"]
    for dev, rv in MOUNTS.items():
        assert tuple(d[dev]["rotvec_deg"]) == rv
        assert "Task 10a-cam0, 2026-11-28" in d[dev]["_provenance"]
        assert "/tmp/claude-1000/cam0_mount/results.txt" in d[dev]["_provenance"]
    assert rigmod.cam0_mounts() == MOUNTS


def test_rig_mount_lookup_and_unknown_device(caplog):
    r = rig_for_dataset(GEMINI_META)
    assert r.cam0_mount_rotvec_deg == MOUNTS
    for dev, rv in MOUNTS.items():
        assert r.cam0_mount(dev) == rv
    assert default_rig().cam0_mount("grabette-35ed8c08") == MOUNTS["grabette-35ed8c08"]
    with caplog.at_level(logging.WARNING, logger="grabette_simgen.rig"):
        assert r.cam0_mount("grabette-test-unknown") == (0.0, 0.0, 0.0)
        assert r.cam0_mount("grabette-test-unknown") == (0.0, 0.0, 0.0)
    warned = [rec for rec in caplog.records if "grabette-test-unknown" in rec.getMessage()]
    assert len(warned) == 1                                          # once per device


def test_rig_mount_meta_roundtrip():
    r = rig_for_dataset(GEMINI_META)
    back = rig_from_meta(json.loads(json.dumps(r.to_meta())))
    assert back == r and back.cam0_mount_rotvec_deg == MOUNTS
    # a rig meta written before the mounts existed: no mounts, every device nominal
    old = rig_from_meta({k: v for k, v in r.to_meta().items() if k != "cam0_mount_rotvec_deg"})
    assert old.cam0_mount_rotvec_deg == {}
    assert old.cam0_mount("grabette-35ed8c08") == (0.0, 0.0, 0.0)


# --- geometry ------------------------------------------------------------------------

@pytest.mark.parametrize("rv", [MOUNTS["grabette-35ed8c08"], MOUNTS["grabette-14aafbf5"], (3.0, -5.0, 7.0)])
def test_mount_math(rv):
    """wrist_camera_in_root with a mount == nominal @ Rot(r); the MjModel camera edited by
    apply_cam0_mount (cam_xmat after mj_forward, in the optical frame) matches it."""
    scene = default_rig().scene_xml
    T0, T = wrist_camera_in_root(scene), wrist_camera_in_root(scene, rv)
    np.testing.assert_allclose(T[:3, :3], T0[:3, :3] @ _rot(rv), atol=1e-9)
    np.testing.assert_allclose(T[:3, 3], T0[:3, 3], atol=1e-12)      # no translation
    m = mujoco.MjModel.from_xml_path(str(scene))
    apply_cam0_mount(m, rv)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    root, cam = m.body("grabette_root").id, m.camera("gripette_cam").id
    R_root = d.xmat[root].reshape(3, 3)
    np.testing.assert_allclose(R_root.T @ d.cam_xmat[cam].reshape(3, 3) @ F, T[:3, :3], atol=1e-9)
    np.testing.assert_allclose(R_root.T @ (d.cam_xpos[cam] - d.xpos[root]), T[:3, 3], atol=1e-9)


def _sphere_centroid(rv_render, rv_place, uv_target):
    """Render the floating scene (fisheye, 960x720) with mount `rv_render`; a small bright
    sphere sits 0.3 m along the ray that the KB8 model maps to `uv_target` for a camera
    with mount `rv_place`. Returns the sphere's pixel centroid."""
    from gripette_sim.simulation import inline_scene_xml

    from grabette_simgen.embodiments.floating import FloatingGripette
    rig = default_rig()
    ms = mujoco.MjSpec.from_string(inline_scene_xml(Path(rig.scene_xml).resolve()))
    ms.modelfiledir = str(Path(rig.scene_xml).resolve().parent)
    probe = ms.worldbody.add_body(name="probe", mocap=True)          # movable after compile
    probe.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.004, 0, 0], rgba=[0, 1, 0, 1],
                   contype=0, conaffinity=0)
    model = ms.compile()
    apply_cam0_mount(model, rv_render)
    sim = FloatingGripette(rig).make_sim(model)
    sim.reset_joints(np.zeros(2))                                    # mj_forward
    m, d = sim.model, sim.data
    root = m.body("grabette_root").id
    T_w_root = np.eye(4)
    T_w_root[:3, :3], T_w_root[:3, 3] = d.xmat[root].reshape(3, 3), d.xpos[root]
    T_w_cam = T_w_root @ wrist_camera_in_root(rig.scene_xml, rv_place)
    ray = rig.camera(960, 720).rays(np.asarray([uv_target], float))[0]
    d.mocap_pos[m.body("probe").mocapid[0]] = (T_w_cam @ np.r_[0.3 * ray, 1.0])[:3]
    mujoco.mj_forward(m, d)
    img = sim.render_camera(out_size=(960, 720)).astype(int)
    hit = (img[..., 1] > 150) & (img[..., 0] < 90) & (img[..., 2] < 90)
    assert hit.sum() > 20, hit.sum()
    return np.argwhere(hit).mean(axis=0)[::-1]


def test_render_with_mount():
    """A sphere placed along the ray of a pixel ~200 px off-centre for the 35ed8c08 mount is
    rendered within 2 px of it with that mount, ~20 px away with the nominal one."""
    rv = MOUNTS["grabette-35ed8c08"]
    kb = default_rig().camera(960, 720)
    uv = np.array([kb.cx + 200.0, kb.cy - 40.0])
    c = _sphere_centroid(rv, rv, uv)
    assert np.linalg.norm(c - uv) <= 2.0, (c, uv)
    c0 = _sphere_centroid((0.0, 0.0, 0.0), rv, uv)
    assert 12.0 <= np.linalg.norm(c0 - uv) <= 35.0, (c0, uv)


# --- generation noise / replay ----------------------------------------------------------

def _scene():
    from grabette_simgen.sampling import SceneSample
    return SceneSample(poses={"cube": (0.2, 0.0, 0.0), "tray": (0.2, 0.3, 0.4)},
                       start_T_L=np.eye(4), table_h0=0.2)


@pytest.mark.needs_library
def test_randomization_camera_rotation():
    from grabette_simgen.randomize import sample_randomization
    from grabette_simgen.spec import load_task
    spec = load_task(RED_CUBE)
    cfg = spec.environment.randomize
    assert cfg.camera_rot_jitter_deg == 1.0 and cfg.camera_jitter_m == 0.002  # task defaults (Task 11d)
    mounts = list(MOUNTS.values())

    def draw(seed, mounts=mounts, cfg=cfg):
        return sample_randomization(cfg, _scene(), spec, np.random.default_rng(seed), mounts, _looks()).camera_rot_deg

    np.testing.assert_array_equal(draw(7), draw(7))                 # deterministic in the rng
    used = set()
    for seed in range(200):
        rv = draw(seed)
        near = [i for i, b in enumerate(mounts) if np.all(np.abs(rv - b) <= 1.0 + 1e-12)]
        assert len(near) == 1, rv
        used.add(near[0])
    assert used == {0, 1}                                           # both units drawn
    assert np.all(np.abs(draw(3, mounts=[])) <= 1.0)                # no mounts: around nominal
    off = cfg.model_copy(update={"camera_rot_jitter_deg": 0.0})
    np.testing.assert_array_equal(draw(3, mounts=[], cfg=off), np.zeros(3))
    assert any(np.array_equal(draw(3, cfg=off), b) for b in mounts)  # no jitter: a unit mount


@pytest.mark.needs_library
def test_camera_rotation_leaves_parent_stream_unchanged():
    """The mount draw uses a spawned child stream: the episode rng's later draws and every
    other sampled quantity are identical to a draw without camera noise (= pre-10a-mount)."""
    import dataclasses

    from grabette_simgen.randomize import sample_randomization
    from grabette_simgen.spec import load_task
    spec = load_task(RED_CUBE)
    cfg = spec.environment.randomize
    off = cfg.model_copy(update={"camera_rot_jitter_deg": 0.0})
    for seed in range(20):
        a_rng, b_rng = np.random.default_rng(seed), np.random.default_rng(seed)
        a = sample_randomization(cfg, _scene(), spec, a_rng, list(MOUNTS.values()), _looks())
        b = sample_randomization(off, _scene(), spec, b_rng, [], _looks())      # no draw at all
        assert np.any(a.camera_rot_deg) and not np.any(b.camera_rot_deg)
        da, db = dataclasses.asdict(a), dataclasses.asdict(b)
        da.pop("camera_rot_deg"), db.pop("camera_rot_deg")
        assert repr(da) == repr(db)
        np.testing.assert_array_equal(a_rng.random(8), b_rng.random(8))   # parent stream


@pytest.mark.needs_library
def test_build_scene_rejects_both_mounts(tmp_path):
    from grabette_simgen.embodiments import get_embodiment
    from grabette_simgen.randomize import sample_randomization
    from grabette_simgen.scene import build_scene
    from grabette_simgen.spec import load_task
    spec = load_task(RED_CUBE)
    rand = sample_randomization(spec.environment.randomize, _scene(), spec,
                                np.random.default_rng(0), list(MOUNTS.values()), _looks())
    scene = _scene()
    scene.cam0_mount_deg = MOUNTS["grabette-35ed8c08"]
    with pytest.raises(ValueError, match="both"):
        build_scene(spec, get_embodiment("floating"), scene, rand)


@pytest.mark.needs_library
def test_apply_to_model_rotates_camera():
    from grabette_simgen.randomize import apply_to_model, sample_randomization
    from grabette_simgen.spec import load_task
    spec = load_task(RED_CUBE)
    rand = sample_randomization(spec.environment.randomize, _scene(), spec,
                                np.random.default_rng(1), list(MOUNTS.values()), _looks())
    scene = default_rig().scene_xml
    a, b = mujoco.MjModel.from_xml_path(str(scene)), mujoco.MjModel.from_xml_path(str(scene))
    apply_to_model(a, rand)
    apply_cam0_mount(b, rand.camera_rot_deg)
    cam = a.camera("gripette_cam").id
    np.testing.assert_allclose(a.cam_quat[cam], b.cam_quat[cam], atol=1e-12)


@pytest.mark.needs_library
def test_replay_scene_uses_episode_device_mount_without_jitter():
    """replay.scene_from_episode carries the episode device's mount; build_scene applies it
    exactly (no randomization in replay)."""
    from grabette_simgen.embodiments import get_embodiment
    from grabette_simgen.grounding import load_grounding
    from grabette_simgen.replay import scene_from_episode
    from grabette_simgen.scene import build_scene
    from grabette_simgen.spec import load_task
    spec = load_task(RED_CUBE)
    g = load_grounding(RED_CUBE, spec, pool=False)
    emb = get_embodiment("floating", rig=g.rig)
    for dev, rv in MOUNTS.items():
        e = next(x for x in g.episodes if x["device_id"] == dev)
        scene = scene_from_episode(spec, e, g.rig)
        assert scene.cam0_mount_deg == rv
        model, _ = build_scene(spec, emb, scene, None)
        ref = mujoco.MjModel.from_xml_path(str(g.rig.scene_xml))
        apply_cam0_mount(ref, rv)
        cam = model.camera("gripette_cam").id
        np.testing.assert_allclose(model.cam_quat[cam], ref.cam_quat[ref.camera("gripette_cam").id],
                                   atol=1e-12)
    assert scene_from_episode(spec, e).cam0_mount_deg is None       # no rig: nominal


@pytest.mark.needs_library
def test_run_episode_records_camera_rotation():
    """Generation draws the mount from the embodiment rig's measured units + jitter and
    records it in the randomization info."""
    from grabette_simgen.embodiments import get_embodiment
    from grabette_simgen.grounding import load_grounding
    from grabette_simgen.runner import run_episode
    from grabette_simgen.spec import load_task
    spec = load_task(RED_CUBE)
    g = load_grounding(RED_CUBE, spec)
    emb = get_embodiment("floating", rig=g.rig)
    _, _, info = run_episode(spec, emb, 0, grounding=g, render=False)
    rv = np.asarray(info["randomization"]["camera_rot_deg"])
    assert any(np.all(np.abs(rv - np.asarray(b)) <= 1.0) for b in MOUNTS.values()), rv
