import numpy as np

from grabette_simgen.frames import (
    R_ANCHOR,
    T_to_pose,
    level_frame_from,
    pose_to_T,
    quat_wxyz_to_xyzw,
    quat_xyzw_to_wxyz,
    reanchor,
)


def _random_Ts(rng, n=6):
    Ts = np.tile(np.eye(4), (n, 1, 1))
    for i in range(n):
        Ts[i] = pose_to_T(rng.normal(size=3), rng.normal(size=3) * 0.7)
    return Ts


def test_reanchor_frame0():
    Ts = _random_Ts(np.random.default_rng(0))
    out = reanchor(Ts)
    expect = np.eye(4)
    expect[:3, :3] = R_ANCHOR
    np.testing.assert_allclose(out[0], expect, atol=1e-12)
    # relative motion is preserved up to the anchor rotation
    rel_in = np.linalg.inv(Ts[0]) @ Ts[3]
    np.testing.assert_allclose(out[3], expect @ rel_in, atol=1e-12)


def test_pose_roundtrip():
    rng = np.random.default_rng(1)
    pos, rv = rng.normal(size=3), rng.normal(size=3) * 0.5
    pos2, rv2 = T_to_pose(pose_to_T(pos, rv))
    np.testing.assert_allclose(pos2, pos, atol=1e-12)
    np.testing.assert_allclose(rv2, rv, atol=1e-9)


def test_quat_roundtrip():
    q = np.array([0.5, -0.1, 0.7, 0.2])
    np.testing.assert_allclose(quat_xyzw_to_wxyz(quat_wxyz_to_xyzw(q)), q)
    np.testing.assert_allclose(quat_wxyz_to_xyzw(q), [-0.1, 0.7, 0.2, 0.5])


T_OFF = np.array([0.0129, -0.0194, -0.0009])     # ~ the global frame_fit offset (m)


def test_pose_origin_offset_sign_matches_fit():
    """frame_fit/fit.py model: a point x_D rigid on the root (URDF dcam_left) is at
    x_L = T_L_pose . (x_D - t_off). So at a given dataset pose the fingertip moves by
    R . (-t_off) relative to the no-offset placement."""
    from grabette_simgen.frames import pose_from_root, root_from_pose
    rng = np.random.default_rng(3)
    T_pose = pose_to_T(rng.normal(size=3), rng.normal(size=3) * 0.7)
    F_D = np.array([0.03, -0.05, 0.12, 1.0])                      # a fingertip-like point
    T_root = root_from_pose(T_pose, T_OFF)
    np.testing.assert_allclose(T_root @ F_D, T_pose @ np.r_[F_D[:3] - T_OFF, 1.0], atol=1e-12)
    np.testing.assert_allclose((T_root @ F_D - T_pose @ F_D)[:3], T_pose[:3, :3] @ -T_OFF, atol=1e-12)
    np.testing.assert_allclose(T_root[:3, :3], T_pose[:3, :3], atol=0)    # translation only
    np.testing.assert_allclose(pose_from_root(T_root, T_OFF), T_pose, atol=1e-12)
    # sequences (N,4,4) too
    Ts = _random_Ts(rng)
    np.testing.assert_allclose(pose_from_root(root_from_pose(Ts, T_OFF), T_OFF), Ts, atol=1e-12)


def test_root_poses_L_matches_fit_model():
    """grounding.root_poses_L applies the offset as fit.py's ep_eval does:
    x_L = R0 . (R_rel_k . (x_D - t_off) + t_rel_k) + p0 (scale 1), with T_L0 = (R0, p0)
    the frame-0 POSE-frame pose (table plane; not shifted) and the episode's
    start_T_L = the frame-0 ROOT pose."""
    from openarm_gripette_simu.retarget import relative_poses

    from grabette_simgen.frames import root_from_pose
    from grabette_simgen.grounding import root_poses_L
    rng = np.random.default_rng(4)
    Ts = _random_Ts(rng, 8)
    a = np.zeros((8, 8))
    a[:, :6] = [np.concatenate(T_to_pose(T)) for T in Ts]       # dataset action rows (pose frame)
    T_L0 = pose_to_T(rng.normal(size=3), rng.normal(size=3) * 0.5)
    t_rel, R_rel = relative_poses(a)
    F_D = np.array([0.03, -0.05, 0.12])
    expect = (T_L0[:3, :3] @ (R_rel @ (F_D - T_OFF) + t_rel).T).T + T_L0[:3, 3]
    T_L = root_poses_L(a, root_from_pose(T_L0, T_OFF), T_OFF)
    np.testing.assert_allclose((T_L @ np.r_[F_D, 1.0])[:, :3], expect, atol=1e-12)


def test_level_frame_from_camera_above_table():
    # camera looking 45 deg down at a table 0.2 m below it
    c = np.cos(np.pi / 4)
    n = np.array([0.0, -c, -c])  # table normal toward the camera, in the camera frame
    T = level_frame_from(n, 0.2)
    # L's up axis is the table normal, origin is the camera's foot on the plane
    np.testing.assert_allclose(T[:3, 2], n, atol=1e-12)
    np.testing.assert_allclose(np.linalg.inv(T)[:3, 3], [0, 0, 0.2], atol=1e-12)
    np.testing.assert_allclose(T[:3, :3].T @ T[:3, :3], np.eye(3), atol=1e-12)
