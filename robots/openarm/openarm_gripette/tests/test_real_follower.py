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
    """8 deg per joint from the measured pose: the pose that results is one nobody asked for. Real
    driver and ArmInterface; a refusal sends nothing. The joint limits are known beforehand."""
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
    n, out = len(asked), here + np.radians([500, 0, 0, 0, 0, 0, 0])
    arm.send_command_rad(out)
    assert len(asked) == n
    sent = [follower.bus.mit_writes[-1][m][2] for m in model_to_driver("r").values()]
    np.testing.assert_allclose(np.degrees(arm.clip_to_limits(out)), sent, atol=1e-6)


def test_torque_on_holds_an_arm_too_close_with_a_joint_past_its_limit(follower):
    """Hanging near the column, elbow reading 0.3 deg past its limit: the driver clips every hold
    command. The clipped pose was refused as 'changed and too close', the motors got no command at all
    and the arm fell, while SetTorque had answered success. Real driver, gate and servicer."""
    import numpy as np
    from gripette_core.arm_service import ArmServicer
    from openarm_gripette.grpc_server_real import ArmInterface
    from openarm_gripette.joint_map import model_to_driver
    from openarm_gripette_model import names
    from openarm_gripette_simu.collision_gate import ArmCollisionGate
    from openarm_gripette_simu.kinematics import Kinematics

    gate = ArmCollisionGate(margin=0.008)
    q = np.array([-2.4, -5.1, -38.3, -0.3, -5.8, 2.7, -32.9])
    assert 0.0 < gate.gap(np.radians(q)).dist < 0.008
    motors = model_to_driver("r")
    arm = ArmInterface(follower, motors, names.arm_joints("r"), state_cache_ttl_s=0.0)
    srv = ArmServicer(arm, Kinematics(), np.radians([0, 0, 0, 90, 0, 0, 0]), 0.0, interp_mode="ff2",
                      motor_vel_ff=True, setpoint_gate=gate.as_joint_gate())
    srv.stop()
    bus = follower.bus
    bus.pos.update(zip(motors.values(), map(float, q)))
    bus.mit_writes.clear()
    assert srv.SetTorque(type("R", (), {"enable": True})(), None).success
    for _ in range(50):
        bus.pos["joint_1"] -= 0.02                               # it sags a little all the time
        srv._tick()
    assert len(bus.mit_writes) == 50
    sent = np.array([[w[m][2] for m in motors.values()] for w in bus.mit_writes])
    q[3] = 0.0                                                   # as clipped
    np.testing.assert_allclose(sent, np.tile(q, (50, 1)), atol=1e-6)     # one fixed pose: no creep
    assert not any(w[m][3] for w in bus.mit_writes for m in w)
