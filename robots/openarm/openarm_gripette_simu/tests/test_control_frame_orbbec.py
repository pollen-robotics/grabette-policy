"""The control frame `oak_l` is the Orbbec dataset pose frame P (Task 21).

robot.urdf / robot.xml were hand-edited (2026-12-01, pending the Onshape fix):
oak_l moved from the old OAK camera of the CAD to P = Gemini dcam_left + the rig
hand-eye correction, so the policy's deltas are applied to the frame the data
was recorded in. P relative to the wrist camera comes from the Grabette rig
(grabette_simgen: floating dcam_left scene + assets/rig_corrections.json), not
available on this branch, so it is pinned here. A re-export from Onshape that
drops the hand edit fails here.
    uv run pytest robots/openarm/openarm_gripette_simu/tests/test_control_frame_orbbec.py
"""
import mujoco
import numpy as np
import pytest
from openarm_gripette_model import OPENARM_RIGHT_XML

from openarm_gripette_simu.kinematics import CAMERA_FRAME, CONTROL_FRAME, Kinematics

# P in the wrist camera's optical frame (x right, y down, z forward): the rig's
# T_cam_P = (T_D_cam)^-1 . T_P_D^-1, D = dcam_left, T_P_D = [dR | -t_off] of
# rig_corrections.json "dcam_left" (ChArUco hand-eye 2026-11-28).
T_CAM_P = np.eye(4)
T_CAM_P[:3, :3] = [[0.999830763031, 0.015313611387, -0.010195028331],
                   [-0.017785064775, 0.946311887722, -0.322765398745],
                   [0.00470497262, 0.322892094147, 0.946424090337]]
T_CAM_P[:3, 3] = [-0.00854903456, 0.03626669937, 0.000886579601]


def _rot_err_deg(A, B):
    c = (np.trace(A @ B.T) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def _assert_close(T, T_ref, what):
    pos_mm = 1e3 * np.linalg.norm(T[:3, 3] - T_ref[:3, 3])
    rot_deg = _rot_err_deg(T[:3, :3], T_ref[:3, :3])
    assert pos_mm < 0.01, f"{what}: {pos_mm:.4f} mm"
    assert rot_deg < 0.01, f"{what}: {rot_deg:.4f} deg"


def _mujoco_cam_control():
    """T_cam_oakl from robot.xml (both sites are rigid in j8_a_2_step)."""
    m = mujoco.MjModel.from_xml_path(str(OPENARM_RIGHT_XML))
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)

    def site(n):
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = d.site(n).xmat.reshape(3, 3), d.site(n).xpos
        return T
    return np.linalg.inv(site(CAMERA_FRAME)) @ site(CONTROL_FRAME)


def _placo_cam_control(q):
    """T_cam_oakl from robot.urdf (placo, what the real robot server loads)."""
    kin = Kinematics()
    return np.linalg.inv(kin.forward(q, frame=CAMERA_FRAME)) @ kin.forward(q, frame=CONTROL_FRAME)


def test_control_frame_is_P_in_mujoco():
    _assert_close(_mujoco_cam_control(), T_CAM_P, "robot.xml oak_l vs P")


@pytest.mark.parametrize("q", [np.zeros(7), np.array([0.3, 0.1, -0.2, 1.2, 0.1, 0.4, -0.3])])
def test_control_frame_is_P_in_urdf(q):
    _assert_close(_placo_cam_control(q), T_CAM_P, "robot.urdf oak_l vs P")


def test_urdf_and_mujoco_agree():
    _assert_close(_placo_cam_control(np.zeros(7)), _mujoco_cam_control(), "URDF vs MJCF")
