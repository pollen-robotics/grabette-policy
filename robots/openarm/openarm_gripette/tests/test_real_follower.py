"""OpenArm7Follower.send_action safety (real driver code on a fake bus)."""

import pytest


# RA-1 (driver side): the joint-limit clip maps NaN to the upper limit, so the
# driver must refuse non-finite goals outright instead of moving the arm.
@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_send_action_rejects_non_finite(follower, bad):
    action = {f"joint_{i}.pos": 0.0 for i in range(1, 8)}
    action["joint_4.pos"] = 90.0
    action["joint_2.pos"] = bad
    with pytest.raises(ValueError):
        follower.send_action(action)
    assert follower.bus.mit_writes == []


def test_a_command_the_driver_limits_is_checked_before_it_is_sent(follower):
    """8 deg per joint from the measured pose, or the joint limits: the pose that results is one nobody
    asked for. Real driver and ArmInterface; a refusal sends nothing."""
    import numpy as np
    from gripette_core.arm_service import CommandRefused
    from openarm_gripette.grpc_server_real import ArmInterface
    from openarm_gripette.joint_map import model_to_driver
    from openarm_gripette_model import names

    arm = ArmInterface(follower, model_to_driver("r"), names.arm_joints("r"))
    here, asked, reason = arm.get_positions(), [], [None]

    def gate(q, measured):
        asked.append((q, measured))
        return reason[0]

    arm.clamp_gate = gate
    near = here + np.radians(5)
    arm.send_command_rad(near, np.full(7, 0.1))
    assert not asked and len(follower.bus.mit_writes) == 1       # sent as asked: no second check
    follower.bus.pos.update({m: p for m, p in zip(model_to_driver("r").values(), np.degrees(here))})
    far = here.copy()
    far[3] += np.radians(20)
    reason[0] = "too close"
    with pytest.raises(CommandRefused, match="too close") as e:
        arm.send_command_rad(far, np.full(7, 0.1))
    assert len(follower.bus.mit_writes) == 1
    np.testing.assert_allclose(np.degrees(asked[0][0] - here), [0, 0, 0, 8, 0, 0, 0], atol=1e-6)
    np.testing.assert_allclose(e.value.measured, here, atol=1e-9)
    reason[0] = None
    arm.send_command_rad(far)
    assert len(follower.bus.mit_writes) == 2
    follower.config.max_relative_target = None                   # the joint limits alone
    n = len(asked)
    arm.send_command_rad(here + np.radians([500, 0, 0, 0, 0, 0, 0]))
    assert len(asked) == n + 1
