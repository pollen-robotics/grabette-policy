"""Guards for the OpenArm name registry (issue #42).

1. Every name in `openarm_gripette_model.names` exists in robot.urdf AND in
   robot.xml of the three models (right, left, bimanual = right U left), and
   the models carry no name the registry does not know.
2. No OpenArm joint/frame/link name is spelled as a string literal in code
   outside `names.py` (small explicit allowlist below, each entry justified).
3. The committed models are exactly the 2026-12-03 export (+ postprocess for
   the MJCF), and the reference snapshot (FK/IK/sim/model summary) of the
   right model still matches the one taken on it (task N2).
"""

import ast
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
from openarm_gripette_model import MODEL_DIR, names

REPO = Path(__file__).resolve().parents[4]
SIDE = "r"
# model folder -> the sides it carries (bimanual: both, right arm first).
MODELS = {"openarm_right": ("r",), "openarm_left": ("l",), "openarm_bimanual": ("r", "l")}


# --------------------------------------------------------------------------- #
# 1. Registry <-> model files
# --------------------------------------------------------------------------- #

def _union(fn, sides):
    return {n for s in sides for n in fn(s)}


def _urdf(model):
    root = ET.parse(MODEL_DIR / model / "robot.urdf").getroot()
    joints = {j.get("name"): j.get("type") for j in root.findall("joint")}
    links = {link.get("name") for link in root.findall("link")}
    children = {j.find("child").get("link") for j in root.findall("joint")}
    return joints, links, children


def _mjcf(model):
    root = ET.parse(MODEL_DIR / model / "robot.xml").getroot()
    wb = root.find("worldbody")
    return ({b.get("name") for b in wb.iter("body")},
            {j.get("name") for j in wb.iter("joint")},
            {s.get("name") for s in wb.iter("site")},
            {c.get("name") for c in wb.iter("camera")},
            [a.get("name") for a in root.find("actuator")],
            {a.get("joint") for a in root.find("actuator")},
            [b.get("name") for b in wb.findall("body")])


@pytest.mark.parametrize("model, sides", MODELS.items())
def test_urdf_names_are_exactly_the_registry(model, sides):
    joints, links, children = _urdf(model)
    movable = {n for n, t in joints.items() if t != "fixed"}
    fixed = {n for n, t in joints.items() if t == "fixed"}
    assert movable == _union(names.joints, sides)
    assert fixed == _union(names.frame_joints, sides)
    # URDF frames are dummy links: root + arm bodies + frames, nothing else.
    assert links == ({names.BASE_LINK} | _union(names.links, sides)
                     | _union(names.frames, sides))
    # One root, the unprefixed base_link (shared by both arms in the bimanual).
    assert links - children == {names.BASE_LINK}


@pytest.mark.parametrize("model, sides", MODELS.items())
def test_mjcf_names_are_exactly_the_registry(model, sides):
    bodies, joints, sites, cameras, actuators, act_joints, roots = _mjcf(model)
    assert bodies == {names.BASE_LINK} | _union(names.links, sides)
    assert roots == [names.BASE_LINK]
    assert joints == _union(names.joints, sides)
    assert sites == _union(names.frames, sides)
    # The Gripette camera(s) inserted by postprocess_mujoco.py, one per side.
    assert cameras == _union(names.cameras, sides)
    # Actuators: per side, the 7 arm joints then the 2 fingers, named after
    # their joint (right first in the bimanual).
    assert actuators == [n for s in sides
                         for n in (*names.arm_joints(s), *names.gripper_joints(s))]
    assert act_joints == set(actuators)


def test_no_retired_name_in_any_model():
    """The wrist-roll mimic and its side branch are gone (N2)."""
    for model in MODELS:
        for f in ("robot.urdf", "robot.xml"):
            text = (MODEL_DIR / model / f).read_text()
            assert not [n for n in names.RETIRED_NAMES if f'"{n}"' in text], (model, f)


def _bimanual_vs_single(arrays_of):
    """Max |difference| of world poses: bimanual vs the single-arm models."""
    worst = 0.0
    for side, single in (("r", "openarm_right"), ("l", "openarm_left")):
        a, b = arrays_of("openarm_bimanual", side), arrays_of(single, side)
        assert set(a) == set(b)
        worst = max(worst, max(float(np.max(np.abs(a[k] - b[k]))) for k in a))
    return worst


def test_bimanual_is_right_union_left_limits():
    """Same joint limits/axes in the bimanual as in each single-arm model,
    URDF and MJCF."""
    def urdf_joints(model):
        root = ET.parse(MODEL_DIR / model / "robot.urdf").getroot()
        return {j.get("name"): (j.find("axis").get("xyz") if j.find("axis") is not None else None,
                                None if j.find("limit") is None else
                                (j.find("limit").get("lower"), j.find("limit").get("upper")))
                for j in root.findall("joint")}

    def mjcf_joints(model):
        root = ET.parse(MODEL_DIR / model / "robot.xml").getroot()
        return {j.get("name"): (j.get("axis"), j.get("range"))
                for j in root.find("worldbody").iter("joint")}

    for get in (urdf_joints, mjcf_joints):
        bim = get("openarm_bimanual")
        single = {**get("openarm_right"), **get("openarm_left")}
        assert bim == single


def test_bimanual_is_right_union_left_fk():
    """Random q on both arms: every body and site of the bimanual MJCF, and
    every frame of its URDF (placo), sits where the single-arm model puts it."""
    import mujoco
    import placo
    rng = np.random.default_rng(7)
    qs = {s: rng.uniform(-0.6, 0.6, size=(5, 7)) + np.array([0, 0, 0, 1.0, 0, 0, 0])
          for s in ("r", "l")}

    def mj(model, side):
        m = mujoco.MjModel.from_xml_path(str(MODEL_DIR / model / "robot.xml"))
        d = mujoco.MjData(m)
        out = {}
        for k, q in enumerate(qs[side]):
            for n, v in zip(names.arm_joints(side), q):
                d.joint(n).qpos[0] = v
            mujoco.mj_kinematics(m, d)
            for b in (names.BASE_LINK, *names.links(side)):
                out.setdefault(b, []).append(np.r_[d.body(b).xpos, d.body(b).xmat])
            for s in names.frames(side):
                out.setdefault(s, []).append(np.r_[d.site(s).xpos, d.site(s).xmat])
        return {k: np.array(v) for k, v in out.items()}

    def pl(model, side):
        robot = placo.RobotWrapper(str(MODEL_DIR / model))
        out = {}
        for q in qs[side]:
            for n, v in zip(names.arm_joints(side), q):
                robot.set_joint(n, float(v))
            robot.update_kinematics()
            for f in (*names.links(side), *names.frames(side)):
                out.setdefault(f, []).append(robot.get_T_world_frame(f))
        return {k: np.array(v) for k, v in out.items()}

    assert _bimanual_vs_single(mj) < 1e-9
    assert _bimanual_vs_single(pl) < 1e-9


def test_registry_sides_are_consistent():
    """The left arm is the right arm with the other prefix, nothing else."""
    for fn in (names.joints, names.frames, names.links, names.frame_joints):
        r, l = fn("r"), fn("l")
        assert [n.replace("r_", "l_", 1) for n in r] == list(l)
        assert all(n.startswith("r_") for n in r)
    with pytest.raises(ValueError):
        names.joints("right")


def _registry(side):
    return ({names.BASE_LINK} | set(names.joints(side)) | set(names.frames(side))
            | set(names.links(side)) | set(names.frame_joints(side))
            | set(names.cameras(side)) | {names.control_frame(side)})


def test_aliases_map_onto_the_registry():
    """Every old name maps to a registry name (or one the N2 export
    retired), one-to-one."""
    assert set(names.RIGHT_ALIASES.values()) <= _registry(SIDE) | set(names.RETIRED_NAMES)
    assert len(set(names.RIGHT_ALIASES.values())) == len(names.RIGHT_ALIASES)


def test_rename_map_json_is_the_registry_alias_map():
    """rename_map.json (the list reproduced in Onshape) == names.RIGHT_ALIASES."""
    import json
    from openarm_gripette_model import OPENARM_RIGHT_DIR
    assert json.loads((OPENARM_RIGHT_DIR / "rename_map.json").read_text()) == names.RIGHT_ALIASES


def test_rename_map_is_complete():
    """Every name of the PRE-rename model (URDF links/joints via placo's frame
    list, MJCF bodies/joints/sites/actuators/cameras of the eval scene) is
    either renamed by the map or already a registry name: nothing was left
    with an old name."""
    import json
    before = json.loads((REF / "snapshot_before.json").read_text())
    old = set(before["placo_frame_order"]) - {"universe", "root_joint"}  # placo roots
    for key in ("bodies", "joints", "sites", "actuators", "cameras"):
        old |= {e["name"] for e in before["robot_xml"][key]}
    old |= {e["name"] for e in before["eval_scene"]["cameras"]}
    old.discard("world")  # MuJoCo's implicit world body
    known = _registry(SIDE) | set(names.RETIRED_NAMES)
    not_covered = {n for n in old if names.RIGHT_ALIASES.get(n, n) not in known}
    assert not not_covered, not_covered


@pytest.mark.parametrize("scene, camera", [
    ("table_grasp.xml", names.gripette_camera(SIDE)),     # OpenArm arm scene
    ("table_red_cube.xml", names.gripette_camera(SIDE)),  # OpenArm arm scene
    ("grabette_grasp.xml", "gripette_cam"),               # free-floating Grabette
])
def test_each_scene_renders_from_its_named_camera(scene, camera):
    """The camera Simulation renders from is found BY NAME (id != -1, which
    MuJoCo would render as the free camera), each scene its own name. Same
    loader and lookup as Simulation, without creating a renderer (no GPU)."""
    from gripette_sim.simulation import camera_id
    from openarm_gripette_simu.simulation import (
        CAMERA_NAME, GRABETTE_SCENE_CAM, _load_model)
    assert (CAMERA_NAME, GRABETTE_SCENE_CAM) == (names.gripette_camera(SIDE), "gripette_cam")
    model = _load_model((REPO / "robots/openarm/openarm_gripette_simu/scenes" / scene).resolve())
    cid = camera_id(model, camera)
    assert cid >= 0 and model.camera(cid).name == camera
    # The OpenArm camera rides the gripper link, at the calibrated site.
    if camera == names.gripette_camera(SIDE):
        assert model.body(model.cam_bodyid[cid]).name == names.link(SIDE, "link7")
        assert np.array_equal(model.cam_pos[cid], model.site(names.camera_frame(SIDE)).pos)


def test_a_missing_camera_raises_instead_of_rendering_the_free_camera():
    from gripette_sim.simulation import camera_id
    from openarm_gripette_simu.simulation import _load_model
    model = _load_model((REPO / "robots/openarm/openarm_gripette_simu/scenes"
                         / "grabette_grasp.xml").resolve())
    with pytest.raises(ValueError, match="not in the scene"):
        camera_id(model, names.gripette_camera(SIDE))


def test_real_driver_joint_map_is_unchanged():
    """grpc_server_real's default map is generated from the registry; it must
    still read r_arm_pitch=joint_1 ... r_wrist_pitch=joint_7 (driver order)."""
    pytest.importorskip("lerobot")
    from openarm_gripette.grpc_server_real import DEFAULT_ARM_JOINT_MAP
    # Pinned LITERALLY (not derived from the registry): this is the mapping
    # onto the real motors, so the registry itself must not be able to move it.
    assert DEFAULT_ARM_JOINT_MAP == [
        "r_arm_pitch=joint_1",
        "r_arm_roll=joint_2",
        "r_arm_yaw=joint_3",
        "r_elbow=joint_4",
        "r_wrist_yaw=joint_5",
        "r_wrist_roll=joint_6",
        "r_wrist_pitch=joint_7",
    ]


def test_real_driver_left_joint_map_is_pinned():
    """grpc_server_real --side left: the same driver order onto l_openarm, the
    mapping mirror_arm.py verified on the real left arm (2026-12-07)."""
    pytest.importorskip("lerobot")
    from openarm_gripette.grpc_server_real import default_arm_joint_map
    assert default_arm_joint_map("l") == [
        "l_arm_pitch=joint_1",
        "l_arm_roll=joint_2",
        "l_arm_yaw=joint_3",
        "l_elbow=joint_4",
        "l_wrist_yaw=joint_5",
        "l_wrist_roll=joint_6",
        "l_wrist_pitch=joint_7",
    ]


def test_arm_joint_registry_is_pinned():
    """The arm joint names and ORDER are the servicers' wire contract and the
    real driver's mapping (joint_1..joint_7): pinned literally."""
    assert names.arm_joints("r") == (
        "r_arm_pitch", "r_arm_roll", "r_arm_yaw", "r_elbow",
        "r_wrist_yaw", "r_wrist_roll", "r_wrist_pitch")


# --------------------------------------------------------------------------- #
# 2. No literals outside the registry
# --------------------------------------------------------------------------- #

# New (registry) names, both sides: forbidden as literals everywhere. So are
# the names the N2 export retired (a leftover mimic reference fails here).
REGISTRY = {n for s in names.SIDES for n in _registry(s)} | set(names.RETIRED_NAMES)
# Old names the Gripette shares with other models (reBot, the free-floating
# Grabette scene) and with dataset feature names: forbidden in OpenArm code.
SHARED_OLD = {"proximal", "distal", "camera", "gripper_base", "gripper_center",
              "thumb_tip", "finger_tip", "gripette_cam"}
# Old names that only ever meant the OpenArm (CAD link names, oak_l/oak_r, the
# fixed frame joints): forbidden in OpenArm code and the shared libraries.
OPENARM_ONLY_OLD = set(names.RIGHT_ALIASES) - SHARED_OLD

REGISTRY_SCOPE = ["robots", "libs", "policies"]
OPENARM_ONLY_SCOPE = ["robots/openarm", "libs/gripette-core", "libs/gripette-sim", "policies"]
SHARED_SCOPE = ["robots/openarm"]

# Files exempt from the scan altogether.
EXEMPT_FILES = {
    # THE registry.
    "robots/openarm/openarm_gripette_model/openarm_gripette_model/names.py",
    # This guard: it spells the old names it forbids, and the Grabette
    # scene's own camera name it checks.
    "robots/openarm/openarm_gripette_simu/tests/test_openarm_names.py",
}

# (file, literal) -> expected count. Each one is a NON-OpenArm-model use of a
# spelling the old OpenArm model shared.
ALLOWLIST = {
    # gripette-core: the unprefixed default frame names (reBot's spelling).
    ("libs/gripette-core/gripette_core/kinematics.py", "oak_l"): 1,
    # Dataset feature names (LeRobot `names` of the action / state), not model
    # joints: they are written into every recorded dataset and must not move.
    ("robots/openarm/openarm_gripette_simu/examples/collect_grasp_data.py", "proximal"): 1,
    ("robots/openarm/openarm_gripette_simu/examples/collect_grasp_data.py", "distal"): 1,
    ("robots/openarm/openarm_gripette_simu/examples/collect_grasp_dataset_arm.py", "proximal"): 1,
    ("robots/openarm/openarm_gripette_simu/examples/collect_grasp_dataset_arm.py", "distal"): 1,
    ("robots/openarm/openarm_gripette_simu/examples/collect_reach_dataset.py", "proximal"): 1,
    ("robots/openarm/openarm_gripette_simu/examples/collect_reach_dataset.py", "distal"): 1,
    # The free-floating GRABETTE scene (scenes/grabette_grasp.xml, generated
    # from the grabette repo's model) has its own, unprefixed names.
    ("robots/openarm/openarm_gripette_simu/examples/collect_grasp_dataset.py", "proximal"): 4,
    ("robots/openarm/openarm_gripette_simu/examples/collect_grasp_dataset.py", "distal"): 4,
    ("robots/openarm/openarm_gripette_simu/examples/manual_grasp_test.py", "proximal"): 1,
    ("robots/openarm/openarm_gripette_simu/examples/manual_grasp_test.py", "distal"): 1,
    ("robots/openarm/openarm_gripette_simu/examples/replay_dataset.py", "proximal"): 1,
    ("robots/openarm/openarm_gripette_simu/examples/replay_dataset.py", "distal"): 1,
    ("robots/openarm/openarm_gripette_simu/openarm_gripette_simu/start_collision.py", "finger_tip"): 1,
    ("robots/openarm/openarm_gripette_simu/openarm_gripette_simu/start_collision.py", "thumb_tip"): 1,
    # gen_grabette_grasp: the scene's OUTPUT names (it reads the r_grabette
    # model through names.py since N2).
    ("robots/openarm/openarm_gripette_simu/scenes/gen_grabette_grasp.py", "thumb_tip"): 1,
    ("robots/openarm/openarm_gripette_simu/scenes/gen_grabette_grasp.py", "gripper_center"): 1,
    ("robots/openarm/openarm_gripette_simu/scenes/gen_grabette_grasp.py", "finger_tip"): 1,
    ("robots/openarm/openarm_gripette_simu/scenes/gen_grabette_grasp.py", "proximal"): 1,
    ("robots/openarm/openarm_gripette_simu/scenes/gen_grabette_grasp.py", "distal"): 1,
    # test_pose_frames: the Grabette scene's own site name, and an UNKNOWN
    # pose-frame label that must be refused ("oak_l" is not a pose frame).
    ("robots/openarm/openarm_gripette_simu/tests/test_pose_frames.py", "gripper_center"): 1,
    ("robots/openarm/openarm_gripette_simu/tests/test_pose_frames.py", "oak_l"): 1,
    # The Grabette scene test pins the scene's own names (N2).
    **{("robots/openarm/openarm_gripette_simu/tests/test_grabette_scene.py", n): 1
       for n in ("gripette_cam", "proximal", "distal", "finger_tip", "thumb_tip")},
    # Pins gripette_core's unprefixed default (the reBot's control frame).
    ("robots/openarm/openarm_gripette_simu/tests/test_backcompat_imports.py", "oak_l"): 1,
    # Literal pin of the arm joint order (wire contract / real driver map).
    **{("robots/openarm/openarm_gripette_simu/tests/test_backcompat_imports.py", j): 1
       for j in names.arm_joints("r")},
    # Snapshot output key label ("camera" IK target tag), not a model lookup.
    ("robots/openarm/openarm_gripette_model/tests/reference/ik_worker.py", "camera"): 1,
    # Gate tool that also runs on the PRE-rename tree (no GRABETTE_SCENE_CAM
    # there): the free-floating Grabette scene's own camera name.
    ("robots/openarm/openarm_gripette_model/tests/reference/runtime_diff.py", "gripette_cam"): 1,
    # Grabette model MESH name (its soft fingertip), not an OpenArm body.
    ("robots/openarm/openarm_gripette_simu/scenes/gen_grabette_grasp.py", "distal_soft_tip"): 1,
    # Teleop WebSocket JSON keys sent by the grabette app (a wire format).
    ("robots/openarm/openarm_gripette_simu/examples/teleop_bridge.py", "proximal"): 1,
    ("robots/openarm/openarm_gripette_simu/examples/teleop_bridge.py", "distal"): 1,
}


def _string_literals(path: Path):
    """Non-docstring string constants of a Python file."""
    tree = ast.parse(path.read_text(), filename=str(path))
    docstrings = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            body = node.body
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
                docstrings.add(id(body[0].value))
    for node in ast.walk(tree):
        if (isinstance(node, ast.Constant) and isinstance(node.value, str)
                and id(node) not in docstrings):
            yield node.value


def _py_files(scopes):
    for scope in scopes:
        for p in sorted((REPO / scope).rglob("*.py")):
            rel = p.relative_to(REPO).as_posix()
            if "/.venv/" in rel or rel in EXEMPT_FILES:
                continue
            yield rel, p


def _scan():
    hits = {}
    checks = [(REGISTRY_SCOPE, REGISTRY), (OPENARM_ONLY_SCOPE, OPENARM_ONLY_OLD),
              (SHARED_SCOPE, SHARED_OLD)]
    for scopes, forbidden in checks:
        for rel, p in _py_files(scopes):
            for s in _string_literals(p):
                if s in forbidden:
                    hits[(rel, s)] = hits.get((rel, s), 0) + 1
    return hits


def test_no_openarm_name_literal_outside_the_registry():
    hits = _scan()
    unexpected = {k: v for k, v in hits.items() if ALLOWLIST.get(k) != v}
    stale = {k: v for k, v in ALLOWLIST.items() if k not in hits}
    assert not unexpected, (
        "OpenArm name spelled literally (use openarm_gripette_model.names): "
        f"{unexpected}")
    assert not stale, f"allowlist entries no longer needed: {stale}"


# --------------------------------------------------------------------------- #
# 3. The committed models ARE the export; snapshot regression
# --------------------------------------------------------------------------- #

REF = REPO / "robots/openarm/openarm_gripette_model/tests/reference"
EXPORT = REF / "export_2026-12-07-dcam-depth"
# Tolerances for a run inside pytest, on ANY machine (CI: other CPU, Mesa).
# The exact proofs are machine-independent or local: the pure-XML comparison
# below (exact) and model_diff.py (old vs new tree side by side). Numbers
# here only need to catch a real model change (mm / mrad scale) without
# flaking on rounding: placo IK moves ~1e-10 rad with its process context,
# mesh-derived MuJoCo quantities and a 1500-step contact sim can round
# differently on another CPU.
ATOL = {"repo/ik/": 1e-6, "sim/": 1e-5}
ATOL_DEFAULT = 1e-9
SUMMARY_RTOL, SUMMARY_ATOL = 1e-9, 1e-12


@pytest.mark.parametrize("model", MODELS)
def test_committed_models_are_the_export(model):
    """Exact and machine-independent: robot.urdf is the 2026-12-07-dcam-depth export
    (the 2026-12-03 export + dcam_depth.py)
    byte for byte (sha256 in the manifest), and robot.xml is the raw export
    (committed copy) run through postprocess_mujoco.py, nothing else. A new
    Onshape export (+ dcam_depth.py) must replace export_2026-12-07-dcam-depth/ on purpose."""
    import hashlib
    import json
    manifest = json.loads((EXPORT / "manifest.json").read_text())[model]
    urdf = (MODEL_DIR / model / "robot.urdf").read_bytes()
    assert hashlib.sha256(urdf).hexdigest() == manifest["robot.urdf"]
    raw = (EXPORT / f"{model}.robot.xml").read_text()
    assert hashlib.sha256(raw.encode()).hexdigest() == manifest["robot.xml"]
    sys.path.insert(0, str(REF.parents[1]))
    try:
        import postprocess_mujoco
    finally:
        sys.path.remove(str(REF.parents[1]))
    assert postprocess_mujoco.patch_robot_xml(raw) == (MODEL_DIR / model / "robot.xml").read_text()


def _assert_summary_close(a, b, path=""):
    """Model summary: structure and names exact, float values (stored as
    repr strings) within SUMMARY_RTOL / SUMMARY_ATOL."""
    assert type(a) is type(b), path
    if isinstance(a, dict):
        assert set(a) == set(b), path
        for k in a:
            _assert_summary_close(a[k], b[k], f"{path}/{k}")
    elif isinstance(a, list):
        assert len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            _assert_summary_close(x, y, f"{path}[{i}]")
    elif isinstance(a, str):
        try:
            fa, fb = float(a), float(b)
        except ValueError:
            assert a == b, path
            return
        assert np.isclose(fa, fb, rtol=SUMMARY_RTOL, atol=SUMMARY_ATOL) or (
            np.isnan(fa) and np.isnan(fb)), (path, a, b)
    else:
        assert a == b, path


def test_snapshot_matches_the_d1_reference():
    """FK (placo + MuJoCo), repo FK/IK, pedestal, scripted sim and compiled
    model summary of the right model vs snapshot_d1 (2026-12-07-dcam-depth
    models, task D1). snapshot_d1 vs snapshot_n2 (2026-12-03, task N2) differs
    ONLY in the dcam eyes (placo / repo FK of r_dcam_left, r_dcam_right and
    their _frame links, MuJoCo sites, site pos in the summaries: 13.240 mm
    along their own z); the control pose repo/fk_control_pose is unchanged
    (<= 1e-9). The pre-N2 references (snapshot_before/after) are the
    record of the rename only: the geometry changed since, every difference
    is listed by model_diff.py."""
    sys.path.insert(0, str(REF))
    try:
        import snapshot
    finally:
        sys.path.remove(str(REF))
    ref_a, ref_s = snapshot.load(REF / "snapshot_d1")
    now_a, now_s = snapshot.build()
    for k in ("placo_frame_order", "repo_frame_order"):
        assert sorted(ref_s[k]) == sorted(now_s[k])
        ref_s[k] = now_s[k] = None
    assert set(ref_a) == set(now_a)
    for k, v in now_a.items():
        atol = next((t for pre, t in ATOL.items() if k.startswith(pre)), ATOL_DEFAULT)
        np.testing.assert_allclose(v, ref_a[k], rtol=0, atol=atol, err_msg=k)
    _assert_summary_close(ref_s, now_s)
