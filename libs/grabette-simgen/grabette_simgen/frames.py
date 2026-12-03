"""Pose / frame helpers shared by the scene builder, solvers and the writer.

Conventions
-----------
* A pose is a 4x4 homogeneous matrix T_a_b (frame b expressed in frame a).
* Rotations are stored as axis-angle rotvecs in datasets, as matrices here.
* Quaternions: MuJoCo is (w, x, y, z); scipy/ROS is (x, y, z, w).
"""
import functools
from pathlib import Path

import mujoco
import numpy as np
from openarm_gripette_simu.retarget import level_frame, rotvec_to_matrix
from scipy.spatial.transform import Rotation

from . import names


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
    """T_cam0_L: the level frame L as seen from the frame-0 pose frame (rig root:
    the depth camera's optical frame, dcam_left / oak_l).

    `n` (unit table normal pointing table -> camera) and `h0` (camera height
    above the table) are in that frame-0 frame (OpenCV optical: x right,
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


# Pose-origin correction (rig.Rig.pose_origin_offset_m / pose_origin_rotvec_deg; Task
# 10a-fix, rotation added in 10a-fix2). A dataset's poses are of its SLAM pose origin
# P, which is not exactly the floating scene's root D (URDF dcam_left): a point x_D
# rigid on the gripper is at T_L_pose . (dR x_D - t_off) (frame_fit/v2/fit2.py model,
# handeye.py "fit2 convention"; dR = I is 10a-fix's translation-only model). So the
# root is T_pose_root = [dR | -t_off], and these two helpers are the ONLY place it is
# applied: grounding (dataset -> root poses) and the writer (root -> dataset poses).

def _T_pose_root(t_off, rotvec_deg) -> np.ndarray:
    """T_P<-D = [dR | -t_off], dR = rotation of the rotvec `rotvec_deg` (degrees)."""
    T = np.eye(4)
    T[:3, :3] = Rotation.from_rotvec(np.radians(np.asarray(rotvec_deg, dtype=float))).as_matrix()
    T[:3, 3] = -np.asarray(t_off, dtype=float)
    return T


def root_from_pose(T_pose, t_off, rotvec_deg) -> np.ndarray:
    """(...,4,4) poses of the dataset pose frame P -> poses of the scene root D."""
    return np.asarray(T_pose, dtype=float) @ _T_pose_root(t_off, rotvec_deg)


def pose_from_root(T_root, t_off, rotvec_deg) -> np.ndarray:
    """(...,4,4) poses of the scene root D -> poses of the dataset pose frame P."""
    return np.asarray(T_root, dtype=float) @ np.linalg.inv(_T_pose_root(t_off, rotvec_deg))


# Action frame (Task 28 ablation). A dataset's 6-D poses are those of the rig's pose frame P
# ("P", the default and every dataset before Task 28), or of the wrist camera's NOMINAL optical
# frame ("camera": x right, y down, z forward; rigid on the gripper like P), T_w_cam = T_w_P . Y
# with Y = T_P_cam (`camera_in_pose_frame`). Rows are re-anchored (`reanchor`): D_t = A T_0^-1 T_t,
# A = [R_ANCHOR | 0], so a camera row is A Y^-1 A^-1 . D_t . Y. That is an exact per-row map, so a
# written P dataset converts without regeneration, and a chunk-relative offset T_ref^-1 T_i becomes
# Y^-1 (T_ref^-1 T_i) Y: a rotation about the camera's origin has no camera-frame translation.
# These two functions are the only place the map is applied: the writer / `simgen reframe`
# (P -> camera) and the eval (the policy's camera-frame actions -> P).
ACTION_FRAMES = ("P", "camera")


@functools.lru_cache(maxsize=4)
def camera_in_pose_frame(scene_xml, t_off, rotvec_deg) -> np.ndarray:
    """Y = T_P_cam (4,4): the wrist camera's nominal optical frame (`WRIST_CAMERA`, no cam0 mount
    rotation, no jitter) in the pose frame P of the floating scene `scene_xml` with the
    pose-origin correction (t_off, rotvec_deg): T_P_D . T_D_cam, D = grabette_root. The camera
    the OpenArm's `camera` site matches (embodiments.openarm.control_from_pose_frame).
    Arguments hashable (str / tuples): cached. Callers must not modify the result."""
    m = mujoco.MjModel.from_xml_path(str(scene_xml))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    c, b = m.camera(WRIST_CAMERA).id, m.body(names.ROOT_BODY).id
    T_wc, T_wd = np.eye(4), np.eye(4)
    T_wc[:3, :3], T_wc[:3, 3] = d.cam_xmat[c].reshape(3, 3) @ _F_OPT, d.cam_xpos[c]   # MuJoCo -> optical
    T_wd[:3, :3], T_wd[:3, 3] = d.xmat[b].reshape(3, 3), d.xpos[b]
    return _T_pose_root(t_off, rotvec_deg) @ np.linalg.inv(T_wd) @ T_wc


def _rows_to_T(rows) -> np.ndarray:
    rows = np.asarray(rows, dtype=float).reshape(-1, 6)
    T = np.tile(np.eye(4), (len(rows), 1, 1))
    T[:, :3, :3] = Rotation.from_rotvec(rows[:, 3:6]).as_matrix()
    T[:, :3, 3] = rows[:, :3]
    return T


def _conjugate_rows(rows, L, R) -> np.ndarray:
    """(N,6) [pos, rotvec] rows of poses T -> rows of L . T . R."""
    T = L @ _rows_to_T(rows) @ R
    return np.concatenate([T[:, :3, 3], Rotation.from_matrix(T[:, :3, :3]).as_rotvec()], axis=1)


def camera_rows_from_pose_rows(rows, Y) -> np.ndarray:
    """(N,6) re-anchored poses of P -> re-anchored poses of the camera (Y = T_P_cam), float64."""
    A = np.eye(4)
    A[:3, :3] = R_ANCHOR
    return _conjugate_rows(rows, A @ np.linalg.inv(Y) @ A.T, Y)


def pose_rows_from_camera_rows(rows, Y) -> np.ndarray:
    """Inverse of camera_rows_from_pose_rows: (N,6) re-anchored camera poses -> P's, float64."""
    A = np.eye(4)
    A[:3, :3] = R_ANCHOR
    return _conjugate_rows(rows, A @ Y @ A.T, np.linalg.inv(Y))


def interp_poses(Ts, s) -> np.ndarray:
    """(M,4,4) poses of the sequence Ts (N,4,4) at fractional frame indices s (M,):
    linear position, slerp rotation between frames floor(s) and floor(s) + 1, clamped
    to the first / last frame outside [0, N-1]."""
    Ts = np.asarray(Ts, dtype=float)
    s = np.clip(np.asarray(s, dtype=float), 0.0, len(Ts) - 1)
    i = np.minimum(np.floor(s).astype(int), len(Ts) - 2) if len(Ts) > 1 else np.zeros(len(s), int)
    u = s - i                                                       # in [0, 1]
    j = np.minimum(i + 1, len(Ts) - 1)
    Ra, Rb = Ts[i, :3, :3], Ts[j, :3, :3]
    rel = Rotation.from_matrix(np.einsum("nji,njk->nik", Ra, Rb)).as_rotvec()   # Ra^T Rb
    out = np.tile(np.eye(4), (len(s), 1, 1))
    out[:, :3, :3] = Ra @ Rotation.from_rotvec(u[:, None] * rel).as_matrix()
    out[:, :3, 3] = (1 - u)[:, None] * Ts[i, :3, 3] + u[:, None] * Ts[j, :3, 3]
    return out


# cam0 mount rotation (rig.Rig.cam0_mount, Task 10a-mount): a rotvec (deg) R in the NOMINAL
# optical frame of the wrist camera (x right, y down, z forward), true camera = nominal
# camera rotated by R: R_root_opt_true = R_root_opt_nom @ Rot(R). MuJoCo cameras look along
# -z with +y up, i.e. R_mjcam = R_opt @ F with F = diag(1, -1, -1) (F = F^-1), and cam_quat
# is the camera orientation in its PARENT BODY: R_body_mjcam' = R_body_mjcam @ F @ Rot(R) @ F.
# The camera is rigid on the gripper, so right-multiplying in the camera's own frame gives
# the same relative rotation in the root (pose) frame.
WRIST_CAMERA = names.WRIST_CAMERA
_F_OPT = np.diag([1.0, -1.0, -1.0])


def mount_rotation(rotvec_deg) -> np.ndarray:
    """(3,3) rotation of a cam0 mount rotvec (degrees)."""
    return Rotation.from_rotvec(np.radians(np.asarray(rotvec_deg, dtype=float))).as_matrix()


def apply_cam0_mount(model: mujoco.MjModel, rotvec_deg, camera: str = WRIST_CAMERA) -> None:
    """Rotate the compiled model's wrist camera by the mount rotvec (degrees, optical
    frame; see above), in place. Relative to the camera's current orientation: apply
    it ONCE to a freshly compiled model. Position (cam_pos) is untouched."""
    cam = model.camera(camera).id
    R0 = np.zeros(9)
    mujoco.mju_quat2Mat(R0, model.cam_quat[cam])
    R = R0.reshape(3, 3) @ _F_OPT @ mount_rotation(rotvec_deg) @ _F_OPT
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(R).ravel())
    model.cam_quat[cam] = q


# Constant anchor rotation of every clean-dataset episode (frame-0 action).
R_ANCHOR = rotvec_to_matrix([-1.209, 1.209, -1.209])[0]


# Gripper geometry relative to the floating scene's root body `grabette_root`,
# which IS the rig's pose frame (rig.Rig.scene_xml: dcam_left for the Orbbec
# rig, oak_l for the OAK one). `scene_xml` None = rig.default_rig()'s scene.
# Finger angles are SIM ones (proximal closes toward NEGATIVE in every simgen
# floating scene; see writer.sim_grip_to_real).

@functools.lru_cache(maxsize=4)
def _grasp_model(scene_xml: Path | None = None):
    """The floating scene (loaded once per path) and a scratch MjData for FK."""
    if scene_xml is None:
        from .rig import default_rig               # lazy: rig is light, but keep imports local
        scene_xml = default_rig().scene_xml
    m = mujoco.MjModel.from_xml_path(str(scene_xml))
    return m, mujoco.MjData(m)


def _fk(scene_xml, proximal_sim: float, distal_sim: float):
    m, d = _grasp_model(None if scene_xml is None else Path(scene_xml))
    d.qpos[:] = m.qpos0
    d.qpos[m.joint(names.PROXIMAL).qposadr[0]] = proximal_sim
    d.qpos[m.joint(names.DISTAL).qposadr[0]] = distal_sim
    mujoco.mj_kinematics(m, d)
    return m, d, m.body(names.ROOT_BODY).id


def grasp_point_in_root(scene_xml: Path | None = None) -> np.ndarray:
    """(4,4) pose of the gripper's grasp point (`gripper_center` site, rigid on grip_r)
    in the root (pose) frame."""
    m, d, root = _fk(scene_xml, 0.0, 0.0)
    R = d.xmat[root].reshape(3, 3)
    s = m.site(names.GRIPPER_CENTER).id
    T = np.eye(4)
    T[:3, :3] = R.T @ d.site_xmat[s].reshape(3, 3)
    T[:3, 3] = R.T @ (d.site_xpos[s] - d.xpos[root])
    return T


def fingertip_point_in_root(proximal_sim: float, distal_sim: float,
                            scene_xml: Path | None = None) -> np.ndarray:
    """(4,4) fingertip-midpoint frame in the root (pose) frame.

    Position: midpoint of the `thumb_tip` and `finger_tip` sites, by FK of the
    floating scene at the given SIM joint angles (proximal closes toward
    NEGATIVE; see writer.sim_grip_to_real). Orientation: that of grabette_root.
    """
    m, d, root = _fk(scene_xml, proximal_sim, distal_sim)
    mid = 0.5 * (d.site(names.THUMB_TIP).xpos + d.site(names.FINGER_TIP).xpos)
    T = np.eye(4)
    T[:3, 3] = d.xmat[root].reshape(3, 3).T @ (mid - d.xpos[root])
    return T


def collision_points_in_root(proximal_sim: float, distal_sim: float,
                             scene_xml: Path | None = None) -> np.ndarray:
    """(N,3) vertices of the gripper's collision geoms (the two soft finger tips) in
    the root frame, by FK at the given SIM joint angles. MuJoCo collides a mesh as
    its convex hull, so these bound the contact surface."""
    return _gripper_points_in_root(proximal_sim, distal_sim, True, scene_xml)


def mesh_points_in_root(proximal_sim: float, distal_sim: float,
                        scene_xml: Path | None = None) -> np.ndarray:
    """(N,3) vertices of ALL the gripper's mesh geoms, visual (non-colliding) ones
    included, in the root frame at the given SIM joint angles: the whole visible
    Gripette, e.g. for keeping it above the table."""
    return _gripper_points_in_root(proximal_sim, distal_sim, False, scene_xml)


def _gripper_points_in_root(proximal_sim: float, distal_sim: float, collision_only: bool,
                            scene_xml: Path | None) -> np.ndarray:
    m, d, root = _fk(scene_xml, proximal_sim, distal_sim)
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
