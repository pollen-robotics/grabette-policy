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


def level_frame_from(T0, n, h0: float) -> np.ndarray:
    """T_cam0_L: the level frame L as seen from the frame-0 `oak_l`.

    `n` is the table normal (unit, pointing from the table toward the camera)
    and `h0` the camera height above the table, both expressed in the frame
    that `T0` (pose of the frame-0 oak_l in that frame) refers to. With
    T0 = identity they are directly in the camera frame, which is what the
    frame-0 depth grounding provides.

    L's axes are (forward, left, up) = rows of `level_frame(n_cam)`; its origin
    is the foot of the camera on the table plane, so the camera sits at
    (0, 0, h0) in L and the table top is L's z = 0.
    """
    T0 = np.asarray(T0, dtype=float)
    n_cam = T0[:3, :3].T @ np.asarray(n, dtype=float)
    n_cam = n_cam / np.linalg.norm(n_cam)
    T = np.eye(4)
    T[:3, :3] = level_frame(n_cam).T          # columns = L axes in the camera frame
    T[:3, 3] = -h0 * n_cam                    # plane: n.x = -h0 in the camera frame
    return T


# Constant anchor rotation of every clean-dataset episode (frame-0 action).
R_ANCHOR = rotvec_to_matrix([-1.209, 1.209, -1.209])[0]


def reanchor(Ts) -> np.ndarray:
    """(N,4,4) poses -> T_anchor . T0^-1 . T_t, T_anchor = [R_ANCHOR | 0]."""
    Ts = np.asarray(Ts, dtype=float)
    T_anchor = np.eye(4)
    T_anchor[:3, :3] = R_ANCHOR
    return T_anchor @ np.linalg.inv(Ts[0]) @ Ts
