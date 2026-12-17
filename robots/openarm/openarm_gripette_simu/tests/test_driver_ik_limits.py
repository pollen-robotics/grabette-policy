"""IK limits inside the real driver's joint range (driver_ik_limits, Kinematics(joint_limits=...)).

    uv run pytest robots/openarm/openarm_gripette_simu/tests/test_driver_ik_limits.py
"""
import numpy as np
import pytest

from openarm_gripette_simu.kinematics import (
    ARM_JOINT_NAMES,
    CONTROL_FRAME,
    ROLL_IK_LIMIT,
    WRIST_ROLL,
    Kinematics,
    driver_ik_limits,
)

# openarm_gripette config_openarm7_follower.RIGHT_DEFAULT_JOINTS_LIMITS (deg), joint_1..joint_7
# (not a dependency of this package: copied for the test)
RIGHT_DRIVER_DEG = [(-75, 75), (-9, 90), (-85, 85), (0, 135), (-85, 85), (-40, 40), (-80, 80)]


def _limits(kin):
    m = kin.robot.model
    idx = [kin.robot.get_joint_offset(n) for n in ARM_JOINT_NAMES]
    return np.array([m.lowerPositionLimit[i] for i in idx]), np.array([m.upperPositionLimit[i] for i in idx])


@pytest.fixture(scope="module")
def urdf():
    """The default Kinematics' limits (URDF, wrist roll at ROLL_IK_LIMIT)."""
    return _limits(Kinematics())


def test_default_kinematics_unchanged(urdf):
    lo, hi = urdf
    r = ARM_JOINT_NAMES.index(WRIST_ROLL)
    assert lo[r] == pytest.approx(-ROLL_IK_LIMIT) and hi[r] == pytest.approx(ROLL_IK_LIMIT)
    assert np.all(hi - lo > 0)


def test_driver_ik_limits_intersect(urdf):
    lims = driver_ik_limits(RIGHT_DRIVER_DEG, margin_deg=3.0)
    assert [n for n, _, _ in lims] == ARM_JOINT_NAMES
    lo = np.array([v for _, v, _ in lims])
    hi = np.array([v for _, _, v in lims])
    d = np.radians(np.array(RIGHT_DRIVER_DEG, float))
    m = np.radians(3.0)
    np.testing.assert_allclose(lo, np.maximum(urdf[0], d[:, 0] + m))     # roll: urdf[0] is already -37 deg
    np.testing.assert_allclose(hi, np.minimum(urdf[1], d[:, 1] - m))
    assert lo[1] == pytest.approx(np.radians(-6.0))                      # r_arm_roll: the driver's -9 deg + 3
    with pytest.raises(ValueError):
        driver_ik_limits(RIGHT_DRIVER_DEG[:6])


def test_driver_ik_limits_left():
    """side="l": l_ joint names, l_openarm's URDF ranges, the left driver's mirrored arm roll
    (joint_2 in (-90, 9) deg: IK at most 6 deg)."""
    from openarm_gripette_model import names
    left = [(-75, 75), (-90, 9), (-85, 85), (0, 135), (-85, 85), (-40, 40), (-80, 80)]
    lims = driver_ik_limits(left, side="l")
    assert [n for n, _, _ in lims] == list(names.arm_joints("l"))
    kin = Kinematics(side="l", joint_limits=())
    m = kin.robot.model
    for (n, lo, hi), (lo_d, hi_d) in zip(lims, left):
        i = kin.robot.get_joint_offset(n)
        assert lo == pytest.approx(max(m.lowerPositionLimit[i], np.radians(lo_d + 3.0)))
        want_hi = min(m.upperPositionLimit[i], np.radians(hi_d - 3.0))
        if n == names.wrist_roll("l"):
            assert (lo, hi) == pytest.approx((-ROLL_IK_LIMIT, ROLL_IK_LIMIT))
        else:
            assert hi == pytest.approx(want_hi)
    assert lims[1][2] == pytest.approx(np.radians(6.0))
    assert driver_ik_limits(RIGHT_DRIVER_DEG) == driver_ik_limits(RIGHT_DRIVER_DEG, side="r")


def test_kinematics_joint_limits_enforced():
    """IK towards a pose that needs r_arm_roll < -6 deg: the default Kinematics goes there, the
    driver-aware one stays inside its limits (the override changes the solution)."""
    lims = driver_ik_limits(RIGHT_DRIVER_DEG)
    kin = Kinematics(joint_limits=lims)
    lo, hi = _limits(kin)
    np.testing.assert_allclose(lo, [v for _, v, _ in lims])
    np.testing.assert_allclose(hi, [v for _, _, v in lims])
    q = np.radians([30.0, -30.0, 0.0, 60.0, 0.0, 0.0, 0.0])               # r_arm_roll far below -6 deg
    default = Kinematics()
    T = default.forward(q, frame=CONTROL_FRAME)
    # seeded at the generating configuration: the default IK stays there (it is a solution)
    q_def = default.inverse(T, current_joint_positions=q, n_iter=300, frame=CONTROL_FRAME)
    assert q_def[1] < np.radians(-6.0) - 1e-3
    q_ik = kin.inverse(T, current_joint_positions=q, n_iter=300, frame=CONTROL_FRAME)
    assert np.all(q_ik >= lo - 1e-6) and np.all(q_ik <= hi + 1e-6)
    assert q_ik[1] >= np.radians(-6.0) - 1e-6
