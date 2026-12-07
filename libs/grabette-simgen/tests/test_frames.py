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


T_OFF = np.array([0.0184, -0.0030, -0.0135])     # ~ the hand-eye correction t (m)
DR_DEG = np.array([1.16, 0.59, 0.87])             # ~ its rotation dR (rotvec, deg)


def _dR(rotvec_deg):
    from scipy.spatial.transform import Rotation
    return Rotation.from_rotvec(np.radians(rotvec_deg)).as_matrix()


def test_pose_origin_correction_sign_matches_fit2():
    """frame_fit/v2/fit2.py model (handeye.py "fit2 convention", T_P<-D = [dR | -t]): a
    point x_D rigid on the root (URDF dcam_left) is at x_L = T_L_pose . (dR x_D - t_off).
    dR = 0 is the translation-only 98cf180 convention (x_D - t_off)."""
    from grabette_simgen.frames import pose_from_root, root_from_pose
    rng = np.random.default_rng(3)
    T_pose = pose_to_T(rng.normal(size=3), rng.normal(size=3) * 0.7)
    F_D = np.array([0.03, -0.05, 0.12, 1.0])                      # a fingertip-like point
    T_root = root_from_pose(T_pose, T_OFF, DR_DEG)
    np.testing.assert_allclose(T_root @ F_D, T_pose @ np.r_[_dR(DR_DEG) @ F_D[:3] - T_OFF, 1.0], atol=1e-12)
    np.testing.assert_allclose(pose_from_root(T_root, T_OFF, DR_DEG), T_pose, atol=1e-12)
    # dR = 0: translation only, the fingertip moves by R . (-t_off)
    T_root0 = root_from_pose(T_pose, T_OFF, (0, 0, 0))
    np.testing.assert_allclose((T_root0 @ F_D - T_pose @ F_D)[:3], T_pose[:3, :3] @ -T_OFF, atol=1e-12)
    np.testing.assert_allclose(T_root0[:3, :3], T_pose[:3, :3], atol=0)
    # sequences (N,4,4) too
    Ts = _random_Ts(rng)
    np.testing.assert_allclose(pose_from_root(root_from_pose(Ts, T_OFF, DR_DEG), T_OFF, DR_DEG), Ts, atol=1e-12)


def test_rig_correction_recovers_handeye_X():
    """The vendored dcam_left correction applied to the URDF T_dcam_left<-rpi (the
    floating scene's wrist camera in its root) gives the measured hand-eye
    X = T_P<-rpi (/tmp/claude-1000/handeye/handeye_results.txt, "[C joint s=1]"):
    rotvec [-18.83, 0.43, 0.97] deg, t [9.2, -34.5, 10.8] mm."""
    from scipy.spatial.transform import Rotation

    from grabette_simgen.frames import root_from_pose
    from grabette_simgen.localize import wrist_camera_in_root
    from grabette_simgen.rig import SCENES, rig_correction
    c = rig_correction("dcam_left")
    X = root_from_pose(np.eye(4), c["pose_origin_offset_m"], c["pose_origin_rotvec_deg"]) \
        @ wrist_camera_in_root(SCENES["dcam_left"])
    np.testing.assert_allclose(np.degrees(Rotation.from_matrix(X[:3, :3]).as_rotvec()),
                               [-18.83, 0.43, 0.97], atol=0.05)
    np.testing.assert_allclose(X[:3, 3] * 1e3, [9.2, -34.5, 10.8], atol=0.1)


def test_root_poses_L_matches_fit2_model():
    """grounding.root_poses_L applies the correction as fit2.py's ep_eval does:
    x_L = R0 . (R_rel_k . (dR x_D - t_off) + t_rel_k) + p0 (scale 1), with T_L0 = (R0, p0)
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
    expect = (T_L0[:3, :3] @ (R_rel @ (_dR(DR_DEG) @ F_D - T_OFF) + t_rel).T).T + T_L0[:3, 3]
    T_L = root_poses_L(a, root_from_pose(T_L0, T_OFF, DR_DEG), T_OFF, DR_DEG)
    np.testing.assert_allclose((T_L @ np.r_[F_D, 1.0])[:, :3], expect, atol=1e-12)


def test_interp_poses():
    """Fractional frame indices: exact at integers, linear position / slerp rotation in
    between, clamped to the first / last frame outside the sequence."""
    from scipy.spatial.transform import Rotation

    from grabette_simgen.frames import interp_poses
    Ts = _random_Ts(np.random.default_rng(6), 5)
    np.testing.assert_allclose(interp_poses(Ts, np.arange(5.0)), Ts, atol=1e-12)
    mid = interp_poses(Ts, np.array([1.25]))[0]
    np.testing.assert_allclose(mid[:3, 3], 0.75 * Ts[1, :3, 3] + 0.25 * Ts[2, :3, 3], atol=1e-12)
    rel = Rotation.from_matrix(Ts[1, :3, :3].T @ Ts[2, :3, :3]).as_rotvec()
    np.testing.assert_allclose(mid[:3, :3], Ts[1, :3, :3] @ Rotation.from_rotvec(0.25 * rel).as_matrix(),
                               atol=1e-12)
    np.testing.assert_allclose(interp_poses(Ts, np.array([-2.0, 7.5])), Ts[[0, 4]], atol=1e-12)


def test_level_frame_from_camera_above_table():
    # camera looking 45 deg down at a table 0.2 m below it
    c = np.cos(np.pi / 4)
    n = np.array([0.0, -c, -c])  # table normal toward the camera, in the camera frame
    T = level_frame_from(n, 0.2)
    # L's up axis is the table normal, origin is the camera's foot on the plane
    np.testing.assert_allclose(T[:3, 2], n, atol=1e-12)
    np.testing.assert_allclose(np.linalg.inv(T)[:3, 3], [0, 0, 0.2], atol=1e-12)
    np.testing.assert_allclose(T[:3, :3].T @ T[:3, :3], np.eye(3), atol=1e-12)
