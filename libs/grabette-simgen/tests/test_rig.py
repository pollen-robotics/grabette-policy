"""Rig (pose frame + RPi intrinsics) resolution, the dcam_left floating scene, rendering (Task 10a)."""
import json
import math
import os
import xml.etree.ElementTree as ET
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import cv2  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

from grabette_simgen import names  # noqa: E402
from grabette_simgen import rig as rigmod  # noqa: E402
from grabette_simgen.rig import Rig, default_rig, rig_for_dataset, rig_from_meta  # noqa: E402

RAW_REPO = "glannuzel/put-red-cube-in-green-box-raw"
GEMINI_META = {"device_id": "grabette-14aafbf5", "hand": "right", "urdf": "grabette_right",
               "depth_camera": {"model": "gemini305", "name": "Orbbec Gemini 305",
                                "image_orientation": "rotate_180_in_capture"}}
OAK_META = {"device_id": "grabette-0", "depth_camera": {"model": "oakd"}}
# Expected RPi camera optical frame in the scene root (the r_dcam_right eye = the pre-#42 URDF's
# dcam_left label; frame investigation, from the URDF).
CAM_IN_DCAM_T_MM = (27.0, -37.9, -1.7)
CAM_IN_DCAM_TILT_DEG = 20.0
OLD_SCENE = rigmod.SCENES["oak_l"]


def _episode_dirs(root: Path, metas, intrinsics=None):
    for i, md in enumerate(metas):
        d = root / f"2026112{i}_000000" / "right"
        d.mkdir(parents=True)
        (d / "metadata.json").write_text(json.dumps(md))
        if intrinsics is not None and intrinsics[i] is not None:
            (d / "rpi_camera_intrinsics.json").write_text(json.dumps(intrinsics[i]))
    return root


def _openicc(f=500.0, cx=640.0, cy=490.0):
    d = json.loads(rigmod.VENDORED_INTRINSICS.read_text())
    d["intrinsics"].update(focal_length=f, principal_pt_x=cx, principal_pt_y=cy)
    return d


# --- rig resolution ----------------------------------------------------------------

def test_rig_from_metadata_dict():
    assert rig_for_dataset(GEMINI_META).pose_frame == "dcam_left"
    assert rig_for_dataset(OAK_META).pose_frame == "oak_l"
    assert rig_for_dataset({"device_id": "x"}).pose_frame == "oak_l"     # no depth camera: old rig


def test_rig_local_dirs_vendored_vs_recording(tmp_path):
    r = rig_for_dataset(_episode_dirs(tmp_path / "a", [GEMINI_META, GEMINI_META]))
    assert r.pose_frame == "dcam_left" and r.source.startswith("vendored")
    assert r.scene_xml == rigmod.SCENES["dcam_left"] and r.scene_xml.exists()
    own = _openicc()
    r = rig_for_dataset(_episode_dirs(tmp_path / "b", [GEMINI_META] * 2, [own, own]))
    assert r.source.startswith("recording") and r.intrinsics["fx"] == 500.0


def test_rig_rejects_mixed_datasets(tmp_path):
    with pytest.raises(ValueError, match="pose frame"):
        rig_for_dataset(_episode_dirs(tmp_path / "a", [GEMINI_META, OAK_META]))
    with pytest.raises(ValueError, match="intrinsics"):
        rig_for_dataset(_episode_dirs(tmp_path / "b", [GEMINI_META] * 2, [_openicc(500), _openicc(510)]))


def test_rig_meta_roundtrip():
    r = default_rig()
    assert r.pose_frame == "dcam_left"
    back = rig_from_meta(json.loads(json.dumps(r.to_meta())))
    assert back == r
    assert rig_from_meta(None).pose_frame == "oak_l"           # grounding without a rig: legacy


# --- measured rig correction (Task 10a-fix2; replaces 10a-fix's per-device table) -------
# ChArUco hand-eye on grabette-6867809a (/tmp/claude-1000/handeye/handeye_results.json,
# "C_joint_True", fit2 convention): dR (rotvec, deg) and t_off (m), dcam_left optical frame.
HANDEYE_DR_DEG = (1.164263693180452, 0.5930602429227886, 0.8714892536207658)
HANDEYE_T_M = (0.018362000547227588, -0.0029731692653171478, -0.013497008166842097)


def test_rig_correction_asset():
    c = rigmod.rig_correction("dcam_left")
    np.testing.assert_allclose(c["pose_origin_rotvec_deg"], HANDEYE_DR_DEG, atol=1e-12)
    np.testing.assert_allclose(c["pose_origin_offset_m"], HANDEYE_T_M, atol=1e-15)
    # brief values (rounded): dR [1.16, 0.59, 0.87] deg, t [18.4, -3.0, -13.5] mm
    np.testing.assert_allclose(c["pose_origin_rotvec_deg"], [1.16, 0.59, 0.87], atol=0.005)
    np.testing.assert_allclose(np.asarray(c["pose_origin_offset_m"]) * 1e3, [18.4, -3.0, -13.5], atol=0.05)
    assert -0.12 <= c["cam0_time_offset_s"] <= 0.12
    prov = json.loads(rigmod.RIG_CORRECTIONS.read_text())["dcam_left"]["_provenance_pose"]
    assert prov.startswith("ChArUco hand-eye, grabette-6867809a, 2026-11-28, s=1 joint; "
                           "dcam_left/right swap suspected; replace when URDF fixed")
    assert rigmod.rig_correction("oak_l") == {"pose_origin_offset_m": (0.0, 0.0, 0.0),
                                             "pose_origin_rotvec_deg": (0.0, 0.0, 0.0),
                                             "cam0_time_offset_s": 0.0}


def test_rig_correction_from_metadata_and_meta_roundtrip():
    c = rigmod.rig_correction("dcam_left")
    for dev in ("grabette-14aafbf5", "grabette-35ed8c08", "grabette-unknown"):   # one rig-wide value
        r = rig_for_dataset({**GEMINI_META, "device_id": dev})
        assert r.pose_origin_offset_m == c["pose_origin_offset_m"]
        assert r.pose_origin_rotvec_deg == c["pose_origin_rotvec_deg"]
        assert r.cam0_time_offset_s == c["cam0_time_offset_s"]
    r = rig_for_dataset(GEMINI_META)
    back = rig_from_meta(json.loads(json.dumps(r.to_meta())))
    assert back == r
    assert (back.pose_origin_offset_m, back.pose_origin_rotvec_deg, back.cam0_time_offset_s) == \
        (r.pose_origin_offset_m, r.pose_origin_rotvec_deg, r.cam0_time_offset_s)
    # a rig meta written before these existed: no correction
    keys = ("pose_origin_offset_m", "pose_origin_rotvec_deg", "cam0_time_offset_s")
    old = rig_from_meta({k: v for k, v in r.to_meta().items() if k not in keys})
    assert (old.pose_origin_offset_m, old.pose_origin_rotvec_deg, old.cam0_time_offset_s) == \
        ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 0.0)
    assert rig_for_dataset(OAK_META).pose_origin_rotvec_deg == (0.0, 0.0, 0.0)
    assert default_rig().pose_origin_offset_m == (0.0, 0.0, 0.0)


def test_rig_correction_mixed_devices_and_episode_devices(tmp_path):
    """Per-episode devices in raw-dir order; a mixed-device dataset gets the one rig-wide
    correction (no per-device table any more)."""
    other = {**GEMINI_META, "device_id": "grabette-35ed8c08"}
    root = _episode_dirs(tmp_path / "a", [GEMINI_META, other, other])
    assert rigmod.episode_devices(root) == ["grabette-14aafbf5", "grabette-35ed8c08", "grabette-35ed8c08"]
    c = rigmod.rig_correction("dcam_left")
    assert rig_for_dataset(root).pose_origin_offset_m == c["pose_origin_offset_m"]
    assert not hasattr(rigmod, "pose_origin_offset")                 # per-device lookup is gone


def test_rig_red_cube_is_gemini():
    """The red-cube raw recordings (hub) resolve to the Orbbec dcam_left frame."""
    try:
        r = rig_for_dataset(RAW_REPO)
    except Exception as e:                                    # offline, no hub cache
        pytest.skip(f"raw hub repo unavailable: {e}")
    assert r.pose_frame == "dcam_left"
    assert r.source.startswith("recording")
    assert r.intrinsics == default_rig().intrinsics          # devices ship the canonical file


# --- the dcam_left floating scene ---------------------------------------------------

def _urdf_joints(path):
    out = {}
    for j in ET.parse(path).getroot().findall("joint"):
        o = j.find("origin")
        T = np.eye(4)
        T[:3, :3] = Rotation.from_euler("xyz", [float(v) for v in o.get("rpy").split()]).as_matrix()
        T[:3, 3] = [float(v) for v in o.get("xyz").split()]
        out[j.get("name")] = (j.find("child").get("link"), T)
    return out


def _urdf_link_in_grip(joints, link):
    return next(T for c, T in joints.values() if c == link)


URDF = rigmod.SCENES["dcam_left"].parent / "grabette_right.urdf"


def test_root_to_camera_matches_urdf():
    """RPi camera optical frame in grabette_root (= dcam_left): t ~ (+27.0, -37.9, -1.7) mm,
    20 deg about x, and equal to the vendored URDF's camera-in-dcam_left within 0.1 mm."""
    from grabette_simgen.localize import wrist_camera_in_root
    T = wrist_camera_in_root(rigmod.SCENES["dcam_left"])
    J = _urdf_joints(URDF)
    lift = np.eye(4)                      # D1: the URDF eye is 13.240 mm behind the scene root
    lift[2, 3] = 0.013240
    T_urdf = np.linalg.inv(_urdf_link_in_grip(J, names.DCAM_RIGHT) @ lift) @ \
        _urdf_link_in_grip(J, names.CAMERA_SITE)
    np.testing.assert_allclose(T[:3, 3], T_urdf[:3, 3], atol=1e-4)
    np.testing.assert_allclose(T[:3, :3], T_urdf[:3, :3], atol=1e-5)
    np.testing.assert_allclose(T[:3, 3] * 1e3, CAM_IN_DCAM_T_MM, atol=0.1)
    rv = Rotation.from_matrix(T[:3, :3]).as_rotvec()
    assert abs(math.degrees(np.linalg.norm(rv)) - CAM_IN_DCAM_TILT_DEG) < 0.1
    assert abs(abs(rv[0]) / np.linalg.norm(rv) - 1.0) < 1e-4  # about x


def _sites_in_grip(scene, q_sim):
    m = mujoco.MjModel.from_xml_path(str(scene))
    d = mujoco.MjData(m)
    d.qpos[m.joint(names.PROXIMAL).qposadr[0]], d.qpos[m.joint(names.DISTAL).qposadr[0]] = q_sim
    mujoco.mj_kinematics(m, d)
    g = m.body(names.GRIP).id
    Rg = d.xmat[g].reshape(3, 3)
    return {s: Rg.T @ (d.site(s).xpos - d.xpos[g]) for s in (names.THUMB_TIP, names.FINGER_TIP)}


Q_SIM = [(0.0, 0.0), (-0.4, 0.3), (-0.93, 0.73), (-1.2, 1.0), (-1.5, 0.05)]


@pytest.mark.parametrize("q_sim", Q_SIM)
def test_fingertips_unchanged_vs_old_model(q_sim):
    """Same physical finger pose (same SIM angles: proximal closes negative in both
    scenes): thumb_tip / finger_tip relative to the grip body identical to the old oak_l scene."""
    new, old = _sites_in_grip(rigmod.SCENES["dcam_left"], q_sim), _sites_in_grip(OLD_SCENE, q_sim)
    for s in new:
        np.testing.assert_allclose(new[s], old[s], atol=1e-4, err_msg=s)


@pytest.mark.parametrize("q_sim", Q_SIM)
def test_sim_proximal_sign_vs_urdf(q_sim):
    """The URDF's proximal = REAL convention (+ = closing) = -SIM proximal: the scene's
    finger_tip at q_sim equals the URDF chain at writer.sim_grip_to_real(q_sim)."""
    from grabette_simgen.writer import sim_grip_to_real
    qp, qd = sim_grip_to_real(np.array([q_sim]))[0]
    J = {n: T for n, (_, T) in _urdf_joints(URDF).items()}

    def rz(q):
        T = np.eye(4)
        T[:3, :3] = Rotation.from_euler("z", q).as_matrix()
        return T
    tip = (J[names.PROXIMAL] @ rz(qp) @ J[names.DISTAL] @ rz(qd) @ J[f"{names.FINGER_TIP}_frame"])[:3, 3]
    np.testing.assert_allclose(_sites_in_grip(rigmod.SCENES["dcam_left"], q_sim)[names.FINGER_TIP], tip,
                               atol=1e-4)


# --- intrinsics ---------------------------------------------------------------------

def test_intrinsics_from_calibration():
    """Rig KB8 projection == cv2.fisheye.projectPoints with the OpenICC JSON's K, D
    (fy = focal_length * aspect_ratio), within 0.5 px, at 1296x972 and scaled to 960x720."""
    J = json.loads(rigmod.VENDORED_INTRINSICS.read_text())["intrinsics"]
    f = J["focal_length"]
    K = np.array([[f, 0, J["principal_pt_x"]], [0, f * J["aspect_ratio"], J["principal_pt_y"]], [0, 0, 1.0]])
    D = np.array([J[f"radial_distortion_{i}"] for i in range(1, 5)], dtype=float).reshape(4, 1)
    rng = np.random.default_rng(0)
    P = np.c_[rng.uniform(-0.3, 0.3, (50, 2)), rng.uniform(0.05, 0.5, 50)]
    ref, _ = cv2.fisheye.projectPoints(P.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), K, D)
    ref = ref.reshape(-1, 2)
    cam = default_rig().camera()
    np.testing.assert_allclose(cam.project(P), ref, atol=0.5)
    small = default_rig().camera(960, 720)
    s = 960 / 1296
    np.testing.assert_allclose(small.project(P), (ref + 0.5) * s - 0.5, atol=0.5)
    np.testing.assert_allclose(small.rays(small.project(P)),
                               P / np.linalg.norm(P, axis=1, keepdims=True), atol=1e-6)


def test_fisheye_camera_default_unchanged_and_calib():
    """gripette_sim FisheyeCamera: default = the module's own calibration; calib= remaps
    with the given KB8 (the principal point maps to the pinhole centre)."""
    from gripette_sim import camera as gc
    a = gc.FisheyeCamera()
    mx, my = gc._build_fisheye_remap(a.pinhole_width, a.pinhole_height)
    np.testing.assert_array_equal(a._map_x, mx)
    np.testing.assert_array_equal(a._map_y, my)
    intr = default_rig().intrinsics
    b = gc.FisheyeCamera(calib=intr)
    assert (b.out_width, b.out_height) == (intr["width"], intr["height"])
    u, v = int(round(intr["cx"])), int(round(intr["cy"]))
    assert abs(b._map_x[v, u] - b.pinhole_width / 2) < 1.0
    assert abs(b._map_y[v, u] - b.pinhole_height / 2) < 1.0
    assert not np.allclose(b._map_x, a._map_x)


def test_sim_render_uses_rig_intrinsics():
    """A sim-rendered cube lands where the rig intrinsics project it (<= 3 px), off-centre
    where the stale gripette_sim calibration would put it several px away."""
    from grabette_simgen.embodiments import get_embodiment
    from grabette_simgen.localize import project, segment, wrist_camera_in_root
    from grabette_simgen.sampling import SceneSample
    from grabette_simgen.scene import build_scene
    from grabette_simgen.spec import load_task
    import grabette_simgen

    spec = load_task(Path(grabette_simgen.__file__).parent / "tasks" / "red_cube_green_tray")
    emb = get_embodiment("floating")
    T = np.eye(4)
    T[:3, :3] = np.array([[0, 0, 1.0], [-1, 0, 0], [0, -1, 0]]) @ Rotation.from_euler(
        "x", -50, degrees=True).as_matrix()                  # optical axis forward, 50 deg down
    T[2, 3] = 0.25
    T_oc = wrist_camera_in_root(emb.rig.scene_xml)
    T_L_cam = T @ T_oc
    # cube on the table ~ where a ray 25 deg right of the optical axis hits it
    ray = T_L_cam[:3, :3] @ np.array([math.sin(math.radians(25)), 0.15, 1.0])
    t = -T_L_cam[2, 3] / ray[2]
    cxy = T_L_cam[:3, 3] + t * ray
    scene = SceneSample(poses={"cube": (cxy[0], cxy[1], 0.0), "tray": (-0.1, 0.5, 0.0)},
                        start_T_L=T, table_h0=0.25)
    model, _ = build_scene(spec, emb, scene, None)
    sim = emb.make_sim(model)
    emb.reset(sim, scene)
    img = sim.render_camera(out_size=(960, 720))
    cube = spec.objects["cube"]
    mask = segment(img, cube.rgba, reject_occluded=False)
    assert mask.sum() > 100
    c, s, h = 0.5 * cube.size[0], 0.5 * cube.size[1], cube.size[2]
    P = np.array([[cxy[0] + dx, cxy[1] + dy, z] for dx in (-c, c) for dy in (-s, s) for z in (0, h)])
    Pc = (np.c_[P, np.ones(8)] @ np.linalg.inv(T_L_cam).T)[:, :3]
    proj = np.zeros(mask.shape, np.uint8)
    cv2.fillConvexPoly(proj, cv2.convexHull(np.round(project(Pc, emb.rig)).astype(np.int32)), 1)
    c_mask = np.argwhere(mask).mean(axis=0)[::-1]
    c_proj = np.argwhere(proj).mean(axis=0)[::-1]
    assert np.linalg.norm(c_mask - c_proj) <= 3.0, (c_mask, c_proj)


def test_floating_uses_rig_scene_and_root():
    """The floating embodiment renders through, and roots its gripper at, its rig."""
    from grabette_simgen.embodiments import get_embodiment
    emb = get_embodiment("floating")
    assert emb.rig == default_rig() and emb.base_scene == emb.rig.scene_xml
    old = get_embodiment("floating", rig=Rig(pose_frame="oak_l", scene_xml=OLD_SCENE,
                                            intrinsics=default_rig().intrinsics, source="test"))
    assert old.base_scene == OLD_SCENE


def test_floating_records_pose_origin_correction():
    """Records carry the rig's correction, which the writer applies (sim root -> pose frame)."""
    import dataclasses

    from grabette_simgen.embodiments import get_embodiment
    from grabette_simgen.grounding import load_grounding
    from grabette_simgen.runner import run_episode
    from grabette_simgen.spec import load_task
    import grabette_simgen

    rig = dataclasses.replace(default_rig(), pose_origin_offset_m=HANDEYE_T_M,
                              pose_origin_rotvec_deg=HANDEYE_DR_DEG)
    task = Path(grabette_simgen.__file__).parent / "tasks" / "red_cube_green_tray"
    spec = load_task(task)
    rec, _, _ = run_episode(spec, get_embodiment("floating", rig=rig), 0,
                            grounding=load_grounding(task, spec), render=False)
    assert rec.meta["pose_origin_offset_m"] == HANDEYE_T_M
    assert rec.meta["pose_origin_rotvec_deg"] == HANDEYE_DR_DEG
