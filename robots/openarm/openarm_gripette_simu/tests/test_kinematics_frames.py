"""IK refuses a frame it cannot convert (review I1, issue #42).

Before: `inverse()` treated any frame name it did not know as a CAMERA target,
so a stale spelling (e.g. the pre-#42 `oak_l`) silently solved for the wrong
frame (8.6 mm off on the control frame) while `forward()` raised.
"""

import numpy as np
import pytest
from openarm_gripette_model import names

from openarm_gripette_simu.kinematics import (
    CAMERA_FRAME,
    CONTROL_FRAME,
    GRIPPER_FRAME,
    Kinematics,
)

HOME = np.array([0.0, 0.0, 0.0, 1.57, 0.0, 0.0, 0.0])
# The pre-#42 spelling of the control frame.
OLD_CONTROL = next(k for k, v in names.RIGHT_ALIASES.items() if v == names.depth_camera_frame("r"))


@pytest.fixture(scope="module")
def kin():
    return Kinematics()


@pytest.mark.parametrize("frame", [
    OLD_CONTROL,                  # stale pre-rename spelling
    names.tip_frames("r")[0],     # a real frame IK does not convert
    "no_such_frame",
])
def test_inverse_raises_on_a_frame_it_cannot_convert(kin, frame):
    T = kin.forward(HOME)
    q_before = kin.get_arm_joints()
    with pytest.raises(ValueError, match="frame"):
        kin.inverse(T, current_joint_positions=HOME, frame=frame)
    # Refused before touching the solver state.
    assert np.array_equal(kin.get_arm_joints(), q_before)


@pytest.mark.parametrize("frame", [None, CONTROL_FRAME, GRIPPER_FRAME, CAMERA_FRAME])
def test_inverse_accepts_the_three_spec_frames(kin, frame):
    T = kin.forward(HOME, frame=frame)
    q = kin.inverse(T, current_joint_positions=HOME, n_iter=100, frame=frame)
    assert np.linalg.norm(kin.forward(q, frame=frame)[:3, 3] - T[:3, 3]) < 1e-4
