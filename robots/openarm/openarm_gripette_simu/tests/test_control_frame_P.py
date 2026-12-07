"""The control pose is the data pose frame P = r_dcam_left . T_dcamleft_P (N2).

P is not a model frame: the 2026-12-03 export has the Orbbec left eye
(`r_dcam_left`) and the calibrated offset lives in ONE place
(openarm_gripette_model.control_frame). P has its own VIRTUAL name
(names.control_frame = `r_control`, not in the URDF), resolved by gripette_core
from the base frame + offset, so the sim and real servers serve P, and FK on
`r_dcam_left` stays the raw eye (no double offset possible). GATE: P must reproduce the hand-edited `oak_l` of
branch fix/gripette-control-frame-orbbec (975de17, not merged), both expressed
in the wrist pitch link (r_link7 = old j8_a_2_step), within 0.01 mm / 0.001 deg.
    uv run pytest robots/openarm/openarm_gripette_simu/tests/test_control_frame_P.py
"""
import mujoco
import numpy as np
import pytest
from openarm_gripette_model import OPENARM_RIGHT_XML, control_frame, names
from scipy.spatial.transform import Rotation

from openarm_gripette_simu.kinematics import (
    CAMERA_FRAME, CONTROL_FRAME, CONTROL_OFFSET, DEPTH_CAMERA_FRAME, OPENARM_SPEC,
    Kinematics)

LINK7 = names.link("r", "link7")


def _T(pos, rot):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = rot, pos
    return T


# 975de17's oak_l in j8_a_2_step, copied from that commit (hand edit, P):
# robot.xml site, and robot.urdf joint oak_l_frame (rpy = fixed-axis xyz).
OAK_975_MJCF = _T([0.0590019170979, -0.067387485573, -0.0360976345602], Rotation.from_quat(
    [0.501263493063, -0.503817848719, 0.488483289033, 0.506247530533]).as_matrix())
OAK_975_URDF = _T([0.0590019170979, -0.067387485573, -0.0360976345602], Rotation.from_euler(
    "xyz", [2.15816366411, -1.55239840612, -0.607687143771]).as_matrix())
# 975de17's test: P in the wrist camera's optical frame (rig T_cam_P).
T_CAM_P = _T([-0.00854903456, 0.03626669937, 0.000886579601],
             [[0.999830763031, 0.015313611387, -0.010195028331],
              [-0.017785064775, 0.946311887722, -0.322765398745],
              [0.00470497262, 0.322892094147, 0.946424090337]])
QS = [np.zeros(7), np.array([0.3, 0.1, -0.2, 1.2, 0.1, 0.4, -0.3]),
      np.array([-0.5, 0.6, 0.9, 2.0, -1.0, -0.6, 1.2])]


def _err(A, B):
    """(mm, deg) between two poses."""
    d = np.linalg.inv(A) @ B
    return (1e3 * float(np.linalg.norm(A[:3, 3] - B[:3, 3])),
            float(np.degrees(np.linalg.norm(Rotation.from_matrix(d[:3, :3]).as_rotvec()))))


@pytest.fixture(scope="module")
def kin():
    return Kinematics()


def _mujoco_link7_P():
    """P in r_link7 from robot.xml: the r_dcam_left site . offset."""
    m = mujoco.MjModel.from_xml_path(str(OPENARM_RIGHT_XML))
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    link7 = _T(d.body(LINK7).xpos, d.body(LINK7).xmat.reshape(3, 3))
    site = _T(d.site(DEPTH_CAMERA_FRAME).xpos, d.site(DEPTH_CAMERA_FRAME).xmat.reshape(3, 3))
    return np.linalg.inv(link7) @ site @ np.array(CONTROL_OFFSET)


@pytest.mark.parametrize("ref", [OAK_975_MJCF, OAK_975_URDF], ids=["975de17_xml", "975de17_urdf"])
@pytest.mark.parametrize("q", QS, ids=["zero", "q1", "q2"])
def test_control_pose_equals_975de17_oak_l_in_link7(kin, q, ref):
    """THE gate: placo (what both servers load) at any q."""
    T = np.linalg.inv(kin.forward(q, frame=LINK7)) @ kin.forward(q)   # default = control
    mm, deg = _err(T, ref)
    assert mm <= 0.01 and deg <= 0.001, f"{mm:.5f} mm, {deg:.5f} deg"


@pytest.mark.parametrize("ref", [OAK_975_MJCF, OAK_975_URDF], ids=["975de17_xml", "975de17_urdf"])
def test_mujoco_control_pose_equals_975de17_oak_l(ref):
    mm, deg = _err(_mujoco_link7_P(), ref)
    assert mm <= 0.01 and deg <= 0.001, f"{mm:.5f} mm, {deg:.5f} deg"


def test_control_pose_in_the_wrist_camera_is_the_rig_P(kin):
    """975de17's own check, against the rig's T_cam_P (the wrist camera site
    is unchanged by the export)."""
    T = np.linalg.inv(kin.forward(QS[1], frame=CAMERA_FRAME)) @ kin.forward(QS[1])
    mm, deg = _err(T, T_CAM_P)
    assert mm <= 0.01 and deg <= 0.001, f"{mm:.5f} mm, {deg:.5f} deg"


def test_control_and_raw_frames_are_distinct_names():
    """P has its own name, absent from the URDF/MJCF; dcam_left is a model frame."""
    assert CONTROL_FRAME == names.control_frame("r") != DEPTH_CAMERA_FRAME
    assert DEPTH_CAMERA_FRAME == names.depth_camera_frame("r") in names.frames("r")
    assert CONTROL_FRAME not in names.frames("r")
    text = OPENARM_RIGHT_XML.read_text() + OPENARM_RIGHT_XML.with_suffix(".urdf").read_text()
    assert f'"{CONTROL_FRAME}"' not in text
    assert OPENARM_SPEC.control_base_frame == DEPTH_CAMERA_FRAME


@pytest.mark.parametrize("q", QS, ids=["zero", "q1", "q2"])
def test_raw_dcam_left_is_the_urdf_frame(kin, q):
    """forward(r_dcam_left) is the URDF frame itself, no offset."""
    T = kin.forward(q, frame=DEPTH_CAMERA_FRAME)
    np.testing.assert_array_equal(T, kin.robot.get_T_world_frame(DEPTH_CAMERA_FRAME))
    # ... and the URDF frame is the MJCF site (export rounding < 0.01 mm).
    m = mujoco.MjModel.from_xml_path(str(OPENARM_RIGHT_XML))
    d = mujoco.MjData(m)
    for n, v in zip(OPENARM_SPEC.joint_names, q):
        d.joint(n).qpos[0] = v
    mujoco.mj_kinematics(m, d)
    site = _T(d.site(DEPTH_CAMERA_FRAME).xpos, d.site(DEPTH_CAMERA_FRAME).xmat.reshape(3, 3))
    mm, deg = _err(T, site)
    assert mm < 0.01 and deg < 0.01


def test_the_offset_is_applied_once_on_the_control_frame_only(kin):
    """forward(control) = raw dcam_left . offset, exactly once: IK to P then
    the raw frame . offset lands on P, while the raw frame itself is ~3.6 mm /
    ~1.6 deg away (what a doubled or missing offset would show). Before D1
    (2026-12-07) the raw eye was ~14 mm away: the 13.240 mm depth is now in
    the model, the file keeps only the lateral part and the rotation."""
    q = QS[1]
    P = kin.forward(q)
    raw = kin.forward(q, frame=DEPTH_CAMERA_FRAME)
    np.testing.assert_allclose(P, raw @ np.array(CONTROL_OFFSET), atol=1e-12)
    mm, deg = _err(raw, P)
    assert 3.5 < mm < 3.7 and 1.5 < deg < 1.7
    sol = kin.inverse(P, current_joint_positions=QS[1] + 0.05, n_iter=300)
    mm, _ = _err(kin.forward(sol, frame=DEPTH_CAMERA_FRAME) @ np.array(CONTROL_OFFSET), P)
    assert mm < 0.5
    doubled = kin.forward(sol) @ np.array(CONTROL_OFFSET)
    assert _err(doubled, P)[0] > 3.0
    assert OPENARM_SPEC.control_offset == CONTROL_OFFSET
    t_mm, rv_deg = control_frame.offset_mm_deg("r")
    np.testing.assert_allclose(np.array(CONTROL_OFFSET)[:3, 3] * 1e3, t_mm, atol=1e-9)
    np.testing.assert_allclose(np.degrees(Rotation.from_matrix(
        np.array(CONTROL_OFFSET)[:3, :3]).as_rotvec()), rv_deg, atol=1e-9)


def test_ik_on_the_control_frame_reaches_P(kin):
    """inverse() takes a P target: round trip through IK lands on P."""
    target = kin.forward(QS[1])
    q = kin.inverse(target, current_joint_positions=QS[1] + 0.05, n_iter=300)
    mm, deg = _err(kin.forward(q), target)
    assert mm < 0.5 and deg < 0.2


def test_left_offset_is_identity_until_calibrated():
    """The left rig is not calibrated: P = l_dcam_left, said explicitly."""
    assert control_frame.CALIBRATED == {"r": True, "l": False}
    np.testing.assert_array_equal(np.array(control_frame.offset_matrix("l")), np.eye(4))


# P in r_link7 BEFORE the dcam depth move (#42 D1), pinned from the cc4e997
# models (2026-12-03 export + the in-code offset t (0.451, -3.579, -13.240) mm):
# placo on robot.urdf and MuJoCo on robot.xml (the two files round the dcam
# rotation differently, 0.01 mm apart, so each has its own pin).
P_PRE_D1_PLACO = _T([0.05900184971010065, -0.06738788685368821, -0.03609768685378062],
                    np.array([0.015108606201154036, -0.9996779752010808, -0.020388131756642253,
                              -0.010503035620535974, 0.020230662844320412, -0.9997401695058739,
                              0.9998306937984113, 0.015318817798615707, -0.010193996264499142]
                             ).reshape(3, 3))
P_PRE_D1_MUJOCO = _T([0.0590019, -0.06738789999999997, -0.03609770000000002],
                     np.array([0.01511224020435335, -0.9996778446070587, -0.020391841451698953,
                               -0.010503091130964676, 0.02023433486621772, -0.9997400946092021,
                               0.9998306382946567, 0.01532248982075261, -0.010193921374640636]
                              ).reshape(3, 3))


@pytest.mark.parametrize("q", QS, ids=["zero", "q1", "q2"])
def test_P_did_not_move_with_the_dcam_depth(kin, q):
    """D1 gate: the eyes moved 13.240 mm back in the model and the calibration
    file lost exactly that z, so P (what the servers drive) is physically the
    same, to 1e-9 m / 1e-9 rad, in placo and in MuJoCo."""
    T = np.linalg.inv(kin.forward(q, frame=LINK7)) @ kin.forward(q)
    np.testing.assert_allclose(T, P_PRE_D1_PLACO, atol=1e-9)
    np.testing.assert_allclose(_mujoco_link7_P(), P_PRE_D1_MUJOCO, atol=1e-9)


def test_camera_calib_override():
    """Kinematics(camera_calib=...): "none" = the bare depth-corrected eye; the
    default file = the default Kinematics; the default spec is not mutated."""
    q = QS[1]
    bare = Kinematics(camera_calib="none")
    np.testing.assert_allclose(bare.forward(q), bare.forward(q, frame=DEPTH_CAMERA_FRAME), atol=1e-12)
    same = Kinematics(camera_calib=control_frame.DEFAULT_FILES["r"])
    np.testing.assert_allclose(same.forward(q), Kinematics().forward(q), atol=1e-12)
    assert OPENARM_SPEC.control_offset == CONTROL_OFFSET
