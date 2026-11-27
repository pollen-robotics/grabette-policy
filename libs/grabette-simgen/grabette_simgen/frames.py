"""Pose / frame helpers shared by the scene builder, solvers and the writer.

Conventions
-----------
* A pose is a 4x4 homogeneous matrix T_a_b (frame b expressed in frame a).
* Rotations are stored as axis-angle rotvecs in datasets, as matrices here.
* Quaternions: MuJoCo is (w, x, y, z); scipy/ROS is (x, y, z, w).
"""
import numpy as np
from openarm_gripette_simu.retarget import level_frame, rotvec_to_matrix
from scipy.spatial.transform import Rotation


def pose_to_T(pos, rotvec) -> np.ndarray:
    """(pos (3,), rotvec (3,)) -> (4,4)."""
    T = np.eye(4)
    T[:3, :3] = rotvec_to_matrix(np.asarray(rotvec, dtype=float))[0]
    T[:3, 3] = pos
    return T


def T_to_pose(T) -> tuple[np.ndarray, np.ndarray]:
    """(4,4) -> (pos (3,), rotvec (3,))."""
    T = np.asarray(T, dtype=float)
    return T[:3, 3].copy(), Rotation.from_matrix(T[:3, :3]).as_rotvec()


def quat_wxyz_to_xyzw(q) -> np.ndarray:
    q = np.asarray(q, dtype=float)
    return np.concatenate([q[..., 1:], q[..., :1]], axis=-1)


def quat_xyzw_to_wxyz(q) -> np.ndarray:
    q = np.asarray(q, dtype=float)
    return np.concatenate([q[..., 3:], q[..., :3]], axis=-1)


def level_frame_from(n, h0: float) -> np.ndarray:
    """T_cam0_L: the level frame L as seen from the frame-0 `oak_l`.

    `n` (unit table normal pointing table -> camera) and `h0` (camera height
    above the table) are in the frame-0 oak_l frame (OpenCV optical: x right,
    y down, z forward). L's axes are (forward = optical axis projected on the
    table, left, up = n); its origin is the point of the table below the
    camera, so the camera sits at (0, 0, h0) in L and the table top is z = 0.
    """
    n = np.asarray(n, dtype=float)
    n = n / np.linalg.norm(n)
    T = np.eye(4)
    T[:3, :3] = level_frame(n).T              # columns = L axes in the camera frame
    T[:3, 3] = -h0 * n                        # plane: n.x = -h0 in the camera frame
    return T


# Constant anchor rotation of every clean-dataset episode (frame-0 action).
R_ANCHOR = rotvec_to_matrix([-1.209, 1.209, -1.209])[0]


# Grasp point = the `gripper_center` site of the Gripette, a fixed frame of the
# `grip_r` body, itself rigidly attached to `grabette_root` (== oak_l). Values
# copied from scenes/grabette_grasp.xml (MuJoCo quats are w, x, y, z);
# tests/test_floating.py checks the composition against mj_forward.
_GRIP_R_IN_OAK = ((0.0373486, 0.0298246, 0.025667), (0.7071068, 0.7071068, 0, 0))
_GRIPPER_CENTER_IN_GRIP_R = ((-0.0373485, 0.0335873, -0.0232), (0.707107, 0, 0, 0.707107))


def _T_from_pos_quat_wxyz(pos, quat) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat(quat_wxyz_to_xyzw(quat)).as_matrix()   # normalizes
    T[:3, 3] = pos
    return T


def grasp_point_in_oak() -> np.ndarray:
    """(4,4) pose of the gripper's grasp point (`gripper_center` site) in the oak_l frame."""
    return _T_from_pos_quat_wxyz(*_GRIP_R_IN_OAK) @ _T_from_pos_quat_wxyz(*_GRIPPER_CENTER_IN_GRIP_R)


def reanchor(Ts) -> np.ndarray:
    """(N,4,4) poses -> T_anchor . T0^-1 . T_t, T_anchor = [R_ANCHOR | 0]."""
    Ts = np.asarray(Ts, dtype=float)
    T_anchor = np.eye(4)
    T_anchor[:3, :3] = R_ANCHOR
    return T_anchor @ np.linalg.inv(Ts[0]) @ Ts
