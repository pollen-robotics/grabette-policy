"""grpc_server_real --side: the side selects the model, joint names, home and control frame (m10, #42).

main() runs end to end against a FAKE arm (no CAN): the follower, the gRPC
server and the servicer are replaced, everything between them is the real
code. Left: l_openarm, l_* joints (driver joint_i -> names.arm_joints("l")[i-1],
the mapping mirror_arm.py verified on the real left arm), l_control = the bare
l_dcam_left (no left calibration file: identity + warning). Right: unchanged,
the very OPENARM_SPEC object and the historical joint map.
"""
import json
import logging
import math
import sys
from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("lerobot")
pytest.importorskip("placo")

from openarm_gripette import grpc_server_real as srv  # noqa: E402
from openarm_gripette.config_openarm7_follower import (  # noqa: E402
    LEFT_DEFAULT_JOINTS_LIMITS,
    RIGHT_DEFAULT_JOINTS_LIMITS,
)
from openarm_gripette_simu.kinematics import driver_ik_limits  # noqa: E402
from openarm_gripette_model import OPENARM_LEFT_DIR, OPENARM_RIGHT_DIR, names  # noqa: E402
from openarm_gripette_model import control_frame as cf  # noqa: E402
from openarm_gripette_simu.kinematics import OPENARM_SPEC  # noqa: E402

IDENTITY = tuple(tuple(float(i == j) for j in range(4)) for i in range(4))


class FakeBus:
    def __init__(self):
        self.calls = []

    def enable_torque(self, num_retry=0):
        self.calls.append("enable")

    def disable_torque(self, num_retry=0):
        self.calls.append("disable")


class FakeFollower:
    """OpenArm7Follower stand-in: joint_i reads 10*i degrees; records actions."""

    def __init__(self, config):
        # the per-side driver limits, as OpenArm7Follower.__init__ sets them
        config.joint_limits = {"left": LEFT_DEFAULT_JOINTS_LIMITS, "right": RIGHT_DEFAULT_JOINTS_LIMITS}[config.side]
        self.config = config
        self.bus = FakeBus()
        self.actions = []

    def connect(self, calibrate=True):
        assert calibrate is False

    def get_observation(self):
        return {f"joint_{i}.pos": 10.0 * i for i in range(1, 8)}

    def send_action(self, action, **kw):
        self.actions.append(action)
        self.action_kw = kw

    def disconnect(self):
        pass


class FakeServer:
    def add_insecure_port(self, addr):
        return 1

    def start(self):
        pass

    def wait_for_termination(self):
        raise KeyboardInterrupt   # main() then runs its normal shutdown

    def stop(self, grace=None):
        pass


def run_main(monkeypatch, *argv):
    got = {}

    def follower(config):
        got["robot"] = FakeFollower(config)
        return got["robot"]

    class Servicer:
        def __init__(self, arm, kin, home, start_time, **kw):
            got.update(arm=arm, kin=kin, home=home, servicer_kw=kw)

        def stop(self):
            pass

    monkeypatch.setattr(srv, "OpenArm7Follower", follower)
    monkeypatch.setattr(srv, "ArmServicer", Servicer)
    monkeypatch.setattr(srv.grpc, "server", lambda *a, **kw: FakeServer())
    monkeypatch.setattr(srv.arm_pb2_grpc, "add_ArmServiceServicer_to_server", lambda *a: None)
    monkeypatch.setattr(sys, "argv", ["grpc_server_real", *argv])
    srv.main()
    return got


def test_left_server_runs_l_openarm_and_l_control(monkeypatch, caplog):
    with caplog.at_level(logging.WARNING):
        got = run_main(monkeypatch, "--side", "left", "--can_port", "can1")
    kin, arm, robot = got["kin"], got["arm"], got["robot"]
    assert robot.config.side == "left" and robot.config.port == "can1"
    assert kin.spec.model_dir == str(OPENARM_LEFT_DIR)
    assert kin.joint_names == list(names.arm_joints("l"))
    assert kin.spec.control_frame == names.control_frame("l")
    assert kin.spec.control_base_frame == names.depth_camera_frame("l")
    # The default P, the same offset as the right (zero since 2026-12-12: P = the IR-left
    # centre), in l_dcam_left; calibrated: no warning.
    assert kin.spec.control_offset == tuple(tuple(r) for r in cf.offset_matrix("r")) == IDENTITY
    assert "no hand-eye calibration" not in caplog.text
    q = np.array(srv.HOME_JOINTS_RAD)
    np.testing.assert_allclose(kin.forward(q), kin.forward(q, names.depth_camera_frame("l"))
                               @ np.array(cf.offset_matrix("l")), atol=1e-12)
    np.testing.assert_array_equal(got["home"], srv.HOME_JOINTS_RAD)
    # driver joint_i -> l arm joint i-1 (the mirror_arm.py mapping), both ways.
    np.testing.assert_allclose(arm.get_positions(), [math.radians(10.0 * i) for i in range(1, 8)])
    arm.send_command_rad(np.radians(np.arange(1.0, 8.0)))
    assert robot.actions[-1] == pytest.approx({f"joint_{i}.pos": float(i) for i in range(1, 8)})
    assert robot.bus.calls[-2:] == ["disable", "disable"]   # shutdown still disables


def test_right_server_is_unchanged(monkeypatch):
    got = run_main(monkeypatch)    # defaults: --side right
    kin, arm = got["kin"], got["arm"]
    assert got["robot"].config.side == "right"
    # OPENARM_SPEC but for its IK limits: the driver's own (test_ik_limits_are_the_drivers)
    assert replace(kin.spec, joint_limits=OPENARM_SPEC.joint_limits) == OPENARM_SPEC
    assert kin.spec.model_dir == str(OPENARM_RIGHT_DIR)
    assert kin.spec.control_offset == tuple(tuple(r) for r in cf.offset_matrix("r"))
    assert srv.default_arm_joint_map("r") == srv.DEFAULT_ARM_JOINT_MAP
    np.testing.assert_allclose(arm.get_positions(), [math.radians(10.0 * i) for i in range(1, 8)])
    assert arm._lerobot_arm_names == [f"joint_{i}" for i in range(1, 8)]


def test_motor_vel_ff_flag_and_velocity_units(monkeypatch):
    """Defaults are ff2 + motor velocity feedforward (benched on both arms);
    --interp_mode exp --no-motor_vel_ff restores the old behaviour. A velocity
    sent with a command reaches the follower in deg/s, keyed by driver joint."""
    old = run_main(monkeypatch, "--interp_mode", "exp", "--no-motor_vel_ff")["servicer_kw"]
    assert old["interp_mode"] == "exp" and old["motor_vel_ff"] is False
    got = run_main(monkeypatch)
    assert got["servicer_kw"]["interp_mode"] == "ff2"
    assert got["servicer_kw"]["motor_vel_ff"] is True
    arm, robot = got["arm"], got["robot"]
    arm.send_command_rad(np.zeros(7))
    assert robot.action_kw == {"limited_check": None}  # no velocity, no gate here: the plain call
    arm.send_command_rad(np.zeros(7), np.radians(np.arange(1.0, 8.0)))
    assert robot.action_kw["velocity_deg_s"] == pytest.approx({f"joint_{i}": float(i) for i in range(1, 8)})


def test_the_right_calibration_file_is_refused_on_the_left(monkeypatch, tmp_path):
    f = tmp_path / "right.json"
    f.write_text(json.dumps({"format": 1, "device": "test", "date": "2026-12-11", "method": "test",
                             "side": "r", "parent_frame": names.depth_camera_frame("r"),
                             "model": cf.MODEL_FRAMES, "t_mm": [0.0, 0.0, 4.7],
                             "rotvec_deg": [0.0, 0.0, 0.0]}))
    with pytest.raises(ValueError, match="not 'l'"):
        run_main(monkeypatch, "--side", "left", "--camera_calib", str(f))


def test_a_right_joint_map_is_refused_on_the_left(monkeypatch):
    with pytest.raises(ValueError, match=names.arm_joints("l")[0]):
        run_main(monkeypatch, "--side", "left", "--arm_joint_map", *srv.DEFAULT_ARM_JOINT_MAP)


# Two arm configurations (deg) on a path of the Gripette into the pedestal column (copied from
# openarm_gripette_simu tests/test_collision_gate.py COLUMN_PATH_DEG): ~10 mm clear, -8 mm through it.
COLUMN_CLEAR = np.radians([-71.44, -6.0, -11.29, 111.81, -9.94, -8.13, 49.04])
COLUMN_HIT = np.radians([-70.35, -6.0, -16.85, 110.17, -11.81, -13.53, 48.59])


def test_ik_limits_are_the_drivers(monkeypatch):
    """The server IK limits are the limits the driver itself clips to (config.joint_limits after
    OpenArm7Follower set the side defaults), shrunk by 3 deg: driver_ik_limits, as the demos."""
    right = run_main(monkeypatch)["kin"]
    assert right.spec.joint_limits == driver_ik_limits([RIGHT_DEFAULT_JOINTS_LIMITS[f"joint_{i}"] for i in range(1, 8)])
    left = run_main(monkeypatch, "--side", "left")["kin"]
    assert left.spec.joint_limits == driver_ik_limits(
        [LEFT_DEFAULT_JOINTS_LIMITS[f"joint_{i}"] for i in range(1, 8)], side="l")


def test_collision_gate_armed_on_the_right(monkeypatch, caplog):
    """Right arm: the servicer gets the collision gate (self + pedestal, 10 mm by default); the
    Gripette into the column is refused, a clear pose passes."""
    with caplog.at_level(logging.INFO):
        got = run_main(monkeypatch)
    gate = got["servicer_kw"]["joint_gate"]
    assert gate is not None and "Collision gate armed: 10 mm" in caplog.text
    assert gate(COLUMN_CLEAR) is None and gate(srv.HOME_JOINTS_RAD) is None
    r = gate(COLUMN_HIT)
    assert r.startswith("body collision") and names.BASE_LINK in r
    assert got["servicer_kw"]["gate_latch_s"] == 1.0       # latch after 1 s of refusals
    sent = got["servicer_kw"]["setpoint_gate"]             # the commands sent: 8 mm, its own model
    assert sent is not gate and sent(COLUMN_CLEAR) is None and "< 8 mm" in sent(COLUMN_HIT)
    wide = run_main(monkeypatch, "--collision_margin_mm", "15", "--collision_gate_latch_s", "2.5")["servicer_kw"]
    assert wide["joint_gate"](COLUMN_CLEAR) is not None    # ~10 mm clear: inside a 15 mm margin
    assert wide["gate_latch_s"] == 2.5


def test_a_margin_the_home_pose_does_not_have_is_refused(monkeypatch):
    """Home is 17 mm clear: a 20 mm margin would refuse Reset's own goal and nearly every move. The
    server says so and stops before the motors are touched."""
    monkeypatch.setattr(FakeFollower, "connect", lambda *a, **kw: pytest.fail("connected"))
    with pytest.raises(SystemExit, match="home pose"):
        run_main(monkeypatch, "--collision_margin_mm", "20")


def test_collision_gate_off_or_unavailable(monkeypatch, caplog):
    """--no_collision_gate: no gate, said loudly. Left arm: the gate model is right-only, so no gate
    and an ERROR saying the arm runs unguarded (as before this gate existed)."""
    with caplog.at_level(logging.WARNING):
        kw = run_main(monkeypatch, "--no_collision_gate")["servicer_kw"]
        assert kw["joint_gate"] is None and kw["setpoint_gate"] is None
    assert "collision gate is OFF" in caplog.text
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        kw = run_main(monkeypatch, "--side", "left")["servicer_kw"]
        assert kw["joint_gate"] is None and kw["setpoint_gate"] is None
    assert any(r.levelno == logging.ERROR and "UNAVAILABLE" in r.getMessage() for r in caplog.records)
