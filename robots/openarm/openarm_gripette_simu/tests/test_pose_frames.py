"""Frame-aware grasp constants (openarm_gripette_simu.pose_frames, N2 fix 1).

The free-floating Grabette scene root moved from the CAD oak_l to P with the
2026-12-03 export. The grasp point (cube mid-V) is a fixed point of the
gripper: its P value must put the cube in the same finger pocket, while old
(OAK-era) datasets keep the validated value.
    uv run pytest robots/openarm/openarm_gripette_simu/tests/test_pose_frames.py
"""
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
import pytest

from openarm_gripette_simu import pose_frames as pf

SCENE = Path(__file__).resolve().parents[1] / "scenes" / "grabette_grasp.xml"
GRIP, ROOT, FREE = "grip_r", "grabette_root", "grabette_freejoint"   # the scene's names


def _T(p, q):
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = pf._rot(q), p
    return M


def test_old_datasets_keep_the_validated_offset():
    np.testing.assert_array_equal(pf.grasp_offset("cad_oak_l"), [0.0027, 0.05123, 0.090])


def test_p_grip_pose_is_the_committed_scene():
    """The pinned grip_r-in-P pose IS the generated scene (regenerating the
    scene without updating pose_frames fails here)."""
    body = next(b for b in ET.parse(SCENE).getroot().iter("body") if b.get("name") == GRIP)
    p, q = pf.GRIP_IN_ROOT["P"]
    assert [float(v) for v in body.get("pos").split()] == list(p)
    assert [float(v) for v in body.get("quat").split()] == list(q)
    assert pf.CURRENT_POSE_FRAME == "P"


def _scene_cube_in_grip(root_pos, root_quat, cube_world):
    m = mujoco.MjModel.from_xml_path(str(SCENE))
    d = mujoco.MjData(m)
    a = m.joint(FREE).qposadr[0]
    d.qpos[a:a + 3], d.qpos[a + 3:a + 7] = root_pos, root_quat
    mujoco.mj_kinematics(m, d)
    G = np.eye(4)
    G[:3, :3], G[:3, 3] = d.body(GRIP).xmat.reshape(3, 3), d.body(GRIP).xpos
    return (np.linalg.inv(G) @ np.r_[cube_world, 1.0])[:3], m, d


def test_cube_sits_in_the_same_finger_pocket_in_the_new_scene():
    """Root placed as the generator does (cube - R . offset): the cube lands
    in grip_r exactly where the OAK-era offset put it (the tuned mid-V)."""
    root_q = pf.gripper_down_quat("P")
    cube = np.array([0.44, -0.142, 0.415])
    root_p = cube - pf._rot(root_q) @ pf.grasp_offset("P")
    in_grip, m, d = _scene_cube_in_grip(root_p, root_q, cube)
    old = np.linalg.inv(_T(*pf.GRIP_IN_ROOT["cad_oak_l"])) @ np.r_[pf.grasp_offset("cad_oak_l"), 1]
    np.testing.assert_allclose(in_grip, old[:3], atol=1e-6)
    # ... which is between the palm and the finger tips (mid-V), not at the
    # tips: 30 mm past gripper_center along the fingers, as tuned (depth 0.090
    # vs palm 0.059 in the old root).
    axis = pf._rot(root_q) @ pf.finger_axis("P")
    depth = float(axis @ (cube - d.site("gripper_center").xpos))
    assert depth == pytest.approx(0.0310, abs=0.001)


def test_finger_axis_points_down_at_the_down_orientation():
    for frame in pf.POSE_FRAMES:
        down = pf._rot(pf.gripper_down_quat(frame)) @ pf.finger_axis(frame)
        np.testing.assert_allclose(down, [0.0, 0.0, -1.0], atol=1e-12)
    np.testing.assert_allclose(pf.gripper_down_quat("cad_oak_l"), [0, 1, 0, 0], atol=1e-12)


def test_old_pose_converts_to_the_same_physical_gripper():
    rng = np.random.default_rng(0)
    q = rng.normal(size=4)
    T_old = _T(rng.uniform(-1, 1, 3), q / np.linalg.norm(q))
    T_new = pf.to_current_frame(T_old, "cad_oak_l")
    np.testing.assert_allclose(T_old @ _T(*pf.GRIP_IN_ROOT["cad_oak_l"]),
                               T_new @ _T(*pf.GRIP_IN_ROOT["P"]), atol=1e-12)
    np.testing.assert_allclose(pf.to_current_frame(T_old, "P"), T_old, atol=1e-15)


def test_dataset_frame_is_never_guessed(tmp_path):
    with pytest.raises(ValueError, match="collector's dataset from before task N2.*cad_oak_l"):
        pf.dataset_pose_frame(tmp_path)
    simgen = tmp_path / "simgen"                  # a grabette-simgen dataset: its rig's frame, never OAK-era
    (simgen / "meta").mkdir(parents=True)
    (simgen / "meta" / "simgen.json").write_text("{}")
    with pytest.raises(ValueError, match="simgen dataset.*tag_pose_frame.py"):
        pf.dataset_pose_frame(simgen)
    assert pf.dataset_pose_frame(tmp_path, "cad_oak_l") == "cad_oak_l"
    with pytest.raises(ValueError, match="unknown pose frame"):
        pf.dataset_pose_frame(tmp_path, "oak_l")
    pf.write_pose_frame(tmp_path)
    assert pf.dataset_pose_frame(tmp_path) == "P"
    with pytest.raises(ValueError, match="contradicts"):
        pf.dataset_pose_frame(tmp_path, "cad_oak_l")
