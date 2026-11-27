"""Pose / frame helpers shared by the scene builder, solvers and the writer.

Conventions
-----------
* A pose is a 4x4 homogeneous matrix T_a_b (frame b expressed in frame a).
* Rotations are stored as axis-angle rotvecs in datasets, as matrices here.
* Quaternions: MuJoCo is (w, x, y, z); scipy/ROS is (x, y, z, w).
"""
import functools

import mujoco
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


@functools.lru_cache(maxsize=1)
def _grasp_model():
    """grabette_grasp.xml (loaded once) and a scratch MjData for FK."""
    from .embodiments.floating import SCENE       # lazy: floating imports this module
    m = mujoco.MjModel.from_xml_path(str(SCENE))
    return m, mujoco.MjData(m)


def fingertip_point_in_oak(proximal_sim: float, distal_sim: float) -> np.ndarray:
    """(4,4) fingertip-midpoint frame in the oak_l (`grabette_root`) frame.

    Position: midpoint of the `thumb_tip` and `finger_tip` sites, by FK of
    grabette_grasp.xml at the given SIM joint angles (proximal closes toward
    NEGATIVE; see writer.sim_grip_to_real). Orientation: that of grabette_root.
    """
    m, d = _grasp_model()
    d.qpos[:] = m.qpos0
    d.qpos[m.joint("proximal").qposadr[0]] = proximal_sim
    d.qpos[m.joint("distal").qposadr[0]] = distal_sim
    mujoco.mj_kinematics(m, d)
    root = m.body("grabette_root").id
    mid = 0.5 * (d.site("thumb_tip").xpos + d.site("finger_tip").xpos)
    T = np.eye(4)
    T[:3, 3] = d.xmat[root].reshape(3, 3).T @ (mid - d.xpos[root])
    return T


def collision_points_in_oak(proximal_sim: float, distal_sim: float) -> np.ndarray:
    """(N,3) vertices of the gripper's collision geoms (the two soft finger tips) in
    the oak_l frame, by FK of grabette_grasp.xml at the given SIM joint angles.
    MuJoCo collides a mesh as its convex hull, so these bound the contact surface."""
    return _gripper_points_in_oak(proximal_sim, distal_sim, collision_only=True)


def mesh_points_in_oak(proximal_sim: float, distal_sim: float) -> np.ndarray:
    """(N,3) vertices of ALL the gripper's mesh geoms, visual (non-colliding) ones
    included, in the oak_l frame at the given SIM joint angles: the whole visible
    Gripette, e.g. for keeping it above the table."""
    return _gripper_points_in_oak(proximal_sim, distal_sim, collision_only=False)


def _gripper_points_in_oak(proximal_sim: float, distal_sim: float, collision_only: bool) -> np.ndarray:
    m, d = _grasp_model()
    d.qpos[:] = m.qpos0
    d.qpos[m.joint("proximal").qposadr[0]] = proximal_sim
    d.qpos[m.joint("distal").qposadr[0]] = distal_sim
    mujoco.mj_kinematics(m, d)
    root = m.body("grabette_root").id
    pts = []
    for g in range(m.ngeom):
        b = int(m.geom_bodyid[g])
        while b > 0 and b != root:                  # keep geoms under grabette_root
            b = int(m.body_parentid[b])
        if b != root or (collision_only and m.geom_contype[g] == 0) \
                or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        mid = m.geom_dataid[g]
        v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
        pts.append(d.geom_xpos[g] + v @ d.geom_xmat[g].reshape(3, 3).T)   # world
    return (np.concatenate(pts) - d.xpos[root]) @ d.xmat[root].reshape(3, 3)


def reanchor(Ts) -> np.ndarray:
    """(N,4,4) poses -> T_anchor . T0^-1 . T_t, T_anchor = [R_ANCHOR | 0]."""
    Ts = np.asarray(Ts, dtype=float)
    T_anchor = np.eye(4)
    T_anchor[:3, :3] = R_ANCHOR
    return T_anchor @ np.linalg.inv(Ts[0]) @ Ts
