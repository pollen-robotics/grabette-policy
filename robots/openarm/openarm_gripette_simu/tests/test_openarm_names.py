"""Guards for the OpenArm name registry (issue #42).

1. Every name in `openarm_gripette_model.names` exists in robot.urdf AND in
   robot.xml, and the models carry no name the registry does not know.
2. No OpenArm joint/frame/link name is spelled as a string literal in code
   outside `names.py` (small explicit allowlist below, each entry justified).
3. The reference snapshot (FK/IK/sim/model summary) still matches the one
   taken before the rename, through the old->new name map.
"""

import ast
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
from openarm_gripette_model import OPENARM_RIGHT_URDF, OPENARM_RIGHT_XML, names

REPO = Path(__file__).resolve().parents[4]
SIDE = "r"


# --------------------------------------------------------------------------- #
# 1. Registry <-> model files
# --------------------------------------------------------------------------- #

def _urdf():
    root = ET.parse(OPENARM_RIGHT_URDF).getroot()
    joints = {j.get("name"): j.get("type") for j in root.findall("joint")}
    links = {link.get("name") for link in root.findall("link")}
    return joints, links


def _mjcf():
    root = ET.parse(OPENARM_RIGHT_XML).getroot()
    wb = root.find("worldbody")
    return ({b.get("name") for b in wb.iter("body")},
            {j.get("name") for j in wb.iter("joint")},
            {s.get("name") for s in wb.iter("site")},
            [a.get("name") for a in root.find("actuator")],
            {a.get("joint") for a in root.find("actuator")})


def test_urdf_names_are_exactly_the_registry():
    joints, links = _urdf()
    movable = {n for n, t in joints.items() if t != "fixed"}
    fixed = {n for n, t in joints.items() if t == "fixed"}
    assert movable == set(names.joints(SIDE))
    assert fixed == set(names.frame_joints(SIDE))
    # URDF frames are dummy links: root + arm bodies + frames, nothing else.
    assert links == {names.BASE_LINK} | set(names.links(SIDE)) | set(names.frames(SIDE))
    # One root, the unprefixed base_link.
    children = {j.find("child").get("link")
                for j in ET.parse(OPENARM_RIGHT_URDF).getroot().findall("joint")}
    assert links - children == {names.BASE_LINK}


def test_mjcf_names_are_exactly_the_registry():
    bodies, joints, sites, actuators, act_joints = _mjcf()
    assert bodies == {names.BASE_LINK} | set(names.links(SIDE))
    roots = ET.parse(OPENARM_RIGHT_XML).getroot().find("worldbody").findall("body")
    assert [b.get("name") for b in roots] == [names.BASE_LINK]
    assert joints == set(names.joints(SIDE))
    assert sites == set(names.frames(SIDE))
    # Actuators: the 7 arm joints then the 2 fingers, named after their joint.
    assert actuators == [*names.arm_joints(SIDE), *names.gripper_joints(SIDE)]
    assert act_joints == set(actuators)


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
            | set(names.cameras(side)))


def test_aliases_map_onto_the_registry():
    """Every old name maps to a registry name, one-to-one."""
    assert set(names.RIGHT_ALIASES.values()) <= _registry(SIDE)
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
    not_covered = {n for n in old
                   if names.RIGHT_ALIASES.get(n, n) not in _registry(SIDE)}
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


def test_arm_joint_registry_is_pinned():
    """The arm joint names and ORDER are the servicers' wire contract and the
    real driver's mapping (joint_1..joint_7): pinned literally."""
    assert names.arm_joints("r") == (
        "r_arm_pitch", "r_arm_roll", "r_arm_yaw", "r_elbow",
        "r_wrist_yaw", "r_wrist_roll", "r_wrist_pitch")


# --------------------------------------------------------------------------- #
# 2. No literals outside the registry
# --------------------------------------------------------------------------- #

# New (registry) names, both sides: forbidden as literals everywhere.
REGISTRY = {n for s in names.SIDES for n in _registry(s)}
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
    ("robots/openarm/openarm_gripette_simu/scenes/gen_grabette_grasp.py", "oak_l"): 1,
    ("robots/openarm/openarm_gripette_simu/scenes/gen_grabette_grasp.py", "camera"): 1,
    ("robots/openarm/openarm_gripette_simu/scenes/gen_grabette_grasp.py", "thumb_tip"): 1,
    ("robots/openarm/openarm_gripette_simu/scenes/gen_grabette_grasp.py", "gripper_center"): 1,
    ("robots/openarm/openarm_gripette_simu/scenes/gen_grabette_grasp.py", "finger_tip"): 1,
    ("robots/openarm/openarm_gripette_simu/scenes/gen_grabette_grasp.py", "proximal"): 1,
    ("robots/openarm/openarm_gripette_simu/scenes/gen_grabette_grasp.py", "distal"): 1,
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
# 3. Snapshot regression
# --------------------------------------------------------------------------- #

REF = REPO / "robots/openarm/openarm_gripette_model/tests/reference"
# Tolerances for a run inside pytest, on ANY machine (CI: other CPU, Mesa).
# The exact proofs are machine-independent or local: the pure-XML comparison
# below (exact) and gate.py (bitwise, old vs new tree side by side). Numbers
# here only need to catch a real model change (mm / mrad scale) without
# flaking on rounding: placo IK moves ~1e-10 rad with its process context,
# mesh-derived MuJoCo quantities and a 1500-step contact sim can round
# differently on another CPU.
ATOL = {"repo/ik/": 1e-6, "sim/": 1e-5}
ATOL_DEFAULT = 1e-9
SUMMARY_RTOL, SUMMARY_ATOL = 1e-9, 1e-12
# Attributes that carry a model NAME (the only values the rename may change).
NAME_ATTRS = {"name", "link", "joint", "joint1", "joint2", "body1", "body2",
              "site", "body", "target", "camera", "tendon"}


def _walk(e, path="", out=None):
    out = [] if out is None else out
    out.append((path + "/" + e.tag, dict(e.attrib), (e.text or "").strip()))
    for i, c in enumerate(e):
        _walk(c, f"{path}/{e.tag}[{i}]", out)
    return out


@pytest.mark.parametrize("fname", ["robot.urdf", "robot.xml"])
def test_model_files_differ_from_pre_rename_only_in_mapped_names(fname):
    """Exact and machine-independent: robot.urdf / robot.xml vs the committed
    pre-rename copies (309f158, tests/reference/model_before/). Same element
    tree (tags, order, text, attribute keys), every attribute value identical
    except name-carrying ones, which must be old -> new through RIGHT_ALIASES,
    and no old name survives. This is the "geometry untouched" proof (limits,
    efforts, inertias, axes, mimic multiplier, mesh poses...).
    A geometry step (new Onshape export) must replace model_before on purpose."""
    from openarm_gripette_model import OPENARM_RIGHT_DIR
    old = _walk(ET.parse(REF / "model_before" / fname).getroot())
    new = _walk(ET.parse(OPENARM_RIGHT_DIR / fname).getroot())
    assert len(old) == len(new)
    renamed = 0
    for (po, ao, to), (pn, an, tn) in zip(old, new):
        assert (po, to, set(ao)) == (pn, tn, set(an)), po
        for k, v in ao.items():
            if an[k] == v:
                continue
            assert k in NAME_ATTRS and names.RIGHT_ALIASES.get(v) == an[k], (po, k, v, an[k])
            renamed += 1
    assert renamed > 0
    survivors = [(p, k, v) for p, a, _ in new for k, v in a.items()
                 if k in NAME_ATTRS and v in names.RIGHT_ALIASES]
    assert not survivors, survivors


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


def test_snapshot_matches_the_pre_rename_reference():
    sys.path.insert(0, str(REF))
    try:
        import snapshot
    finally:
        sys.path.remove(str(REF))
    before_a, before_s = snapshot.load(REF / "snapshot_before")
    after_a, after_s = snapshot.build()
    m = names.RIGHT_ALIASES
    # Frame ORDER in placo follows URDF joint names among siblings (urdfdom
    # std::map); the sets must match, the order may not (see gate.py).
    for k in ("placo_frame_order", "repo_frame_order"):
        assert sorted(snapshot.map_names(before_s[k], m)) == sorted(after_s[k])
        before_s[k] = after_s[k] = None
    mapped = {snapshot.map_key(k, m): k for k in before_a}
    assert set(mapped) == set(after_a)
    for k, v in after_a.items():
        atol = next((t for pre, t in ATOL.items() if k.startswith(pre)), ATOL_DEFAULT)
        np.testing.assert_allclose(v, before_a[mapped[k]], rtol=0, atol=atol, err_msg=k)
    _assert_summary_close(snapshot.map_names(before_s, m), after_s)
