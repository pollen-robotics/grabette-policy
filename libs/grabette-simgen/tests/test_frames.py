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


def test_level_frame_from_camera_above_table():
    # camera looking 45 deg down at a table 0.2 m below it
    c = np.cos(np.pi / 4)
    n = np.array([0.0, -c, -c])  # table normal toward the camera, in the camera frame
    T = level_frame_from(np.eye(4), n, 0.2)
    # L's up axis is the table normal, origin is the camera's foot on the plane
    np.testing.assert_allclose(T[:3, 2], n, atol=1e-12)
    np.testing.assert_allclose(np.linalg.inv(T)[:3, 3], [0, 0, 0.2], atol=1e-12)
    np.testing.assert_allclose(T[:3, :3].T @ T[:3, :3], np.eye(3), atol=1e-12)
