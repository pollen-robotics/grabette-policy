"""grpc_server_real.main() startup ordering (all hardware + gRPC mocked).

No CAN, no sockets: the robot, kinematics and grpc.server are MagicMocks.
"""

import sys
from unittest.mock import MagicMock

import pytest

from openarm_gripette import grpc_server_real as srv
from openarm_gripette.config_openarm7_follower import RIGHT_DEFAULT_JOINTS_LIMITS


@pytest.fixture
def mocked_main(monkeypatch):
    """Patch every hardware / network touchpoint of main(); return the mocks."""
    follower = MagicMock(name="follower")
    # The real driver sets its side limits in __init__ (before connect); main() builds the IK limits from them.
    follower.config.joint_limits = RIGHT_DEFAULT_JOINTS_LIMITS
    server = MagicMock(name="grpc_server")
    server.add_insecure_port.return_value = 1  # bind OK by default
    server.wait_for_termination.side_effect = KeyboardInterrupt
    monkeypatch.setattr(srv, "OpenArm7FollowerConfig", MagicMock())
    monkeypatch.setattr(srv, "OpenArm7Follower", MagicMock(return_value=follower))
    monkeypatch.setattr(srv, "Kinematics", MagicMock())
    monkeypatch.setattr(srv, "ArmServicer", MagicMock())
    monkeypatch.setattr(srv.arm_pb2_grpc, "add_ArmServiceServicer_to_server", MagicMock())
    monkeypatch.setattr(srv.grpc, "server", MagicMock(return_value=server))
    monkeypatch.setattr(sys, "argv", ["grpc_server_real"])
    return follower, server


# RA-5: connect() -> configure() toggles torque on all 7 motors. It used to
# run BEFORE the single-instance port guard, so a second server instance
# briefly dropped torque on an arm the first instance was driving.
def test_port_busy_does_not_touch_motors(mocked_main):
    follower, server = mocked_main
    server.add_insecure_port.return_value = 0  # port already bound
    with pytest.raises(SystemExit):
        srv.main()
    follower.connect.assert_not_called()


# RA-5: an exception after connect() (servicer init, server start) used to
# exit with the motors still enabled and the bus never disconnected.
def test_init_failure_after_connect_disables_and_disconnects(mocked_main, monkeypatch):
    follower, _ = mocked_main
    monkeypatch.setattr(srv, "ArmServicer", MagicMock(side_effect=RuntimeError("boom")))
    with pytest.raises(RuntimeError, match="boom"):
        srv.main()
    follower.connect.assert_called_once()
    follower.bus.disable_torque.assert_called()
    follower.disconnect.assert_called_once()


# RA-14: ArmServicer's max_target_lead_mm default (50) drifted from the CLI /
# README default (80) that the real arm actually runs with. Now one constant,
# DEFAULT_MAX_TARGET_LEAD_MM = 80 (the only hardware-tuned value), is the
# default of the servicer AND of both arms' CLIs; main() also forwards every
# CLI value explicitly.
def test_main_forwards_cli_tuning_to_servicer(mocked_main):
    from gripette_core.arm_service import DEFAULT_MAX_TARGET_LEAD_MM

    srv.main()
    args = srv.parse_args()  # same (mocked) argv as main() saw
    kwargs = srv.ArmServicer.call_args.kwargs
    for name in ("interp_hz", "interp_alpha", "max_ik_jump_deg", "max_ik_jump_violations", "max_target_lead_mm",
                 "interp_mode", "motor_vel_ff"):
        assert kwargs[name] == getattr(args, name), name
    assert args.max_target_lead_mm == DEFAULT_MAX_TARGET_LEAD_MM == 80.0  # README value


def test_normal_shutdown_disables_and_disconnects(mocked_main):
    follower, server = mocked_main
    srv.main()  # wait_for_termination raises KeyboardInterrupt -> clean shutdown
    server.start.assert_called_once()
    follower.bus.disable_torque.assert_called()
    follower.disconnect.assert_called_once()


def test_main_arms_the_collision_gate_before_touching_the_motors(mocked_main, monkeypatch):
    """The gate (and the arm interface it reads) is built before connect(), and reaches the servicer."""
    follower, _ = mocked_main
    gate = object()

    def build(args, side, arm_iface):
        follower.connect.assert_not_called()
        assert isinstance(arm_iface, srv.ArmInterface)
        return gate

    monkeypatch.setattr(srv, "build_collision_gate", build)
    srv.main()
    follower.connect.assert_called_once()
    kwargs = srv.ArmServicer.call_args.kwargs
    assert kwargs["joint_gate"] is gate
    assert kwargs["gate_latch_s"] == srv.COLLISION_GATE_LATCH_S
