"""The collision gate in the real control path: gripette_core's ArmServicer (the class the real and
the sim-eval OpenArm servers run) with ArmCollisionGate.as_joint_gate and the driver-limited IK.

A kinematic arm (measured = last accepted target) starts at the server's HOME; Cartesian deltas move
P to x ~ 0, then toward the pedestal column (+y, orientation held) until the Gripette (r_link7) would
go through it. Without the gate the IK walks the Gripette into the column; with it the command is
refused before the margin is crossed and the arm holds its last accepted pose.

    uv run pytest robots/openarm/openarm_gripette_simu/tests/test_arm_gate_servicer.py
"""
import logging

import numpy as np
import pytest

from gripette_core.arm_service import ArmServicer
from gripette_core.proto import arm_pb2
from gripette_core.rotation import rotation_6d_to_matrix
from openarm_gripette_model import names
from openarm_gripette_simu.collision_gate import GATE_MARGIN, GRIPETTE_ROOT_BODY, ArmCollisionGate
from openarm_gripette_simu.kinematics import Kinematics, driver_ik_limits

# openarm_gripette config_openarm7_follower.RIGHT_DEFAULT_JOINTS_LIMITS (deg), joint_1..joint_7
# (not a dependency of this package: copied, as test_driver_ik_limits.py)
RIGHT_DRIVER_DEG = [(-75, 75), (-9, 90), (-85, 85), (0, 135), (-85, 85), (-40, 40), (-80, 80)]
HOME = np.array([0.0, 0.0, 0.0, 1.57, 0.0, 0.0, 0.0])       # grpc_server_real.HOME_JOINTS_RAD
MIN_COMMAND_GAP = 0.008                                      # m: 2 of the 10 mm margin for the interpolator
STEP = 0.005                                                 # m per command
PATH = [(-1.0, 0.0, 0.0)] * 58 + [(0.0, 1.0, 0.0)] * 30      # base frame: to x ~ 0, then into the column
LIMITS = driver_ik_limits(RIGHT_DRIVER_DEG)


class KinematicArm:
    """ArmInterface stand-in: measured joints = the last accepted IK target (set by the test)."""

    def __init__(self, q):
        self.q = np.array(q, float)

    def get_positions(self):
        return self.q.copy()

    def send_command_rad(self, q, v=None):
        pass

    def set_torque(self, enable):
        pass


@pytest.fixture(scope="module")
def kin():
    # grpc_server_real's IK: weights 100 / 10, the driver's limits
    return Kinematics(position_weight=100.0, orientation_weight=10.0, joint_limits=LIMITS)


@pytest.fixture(scope="module")
def gate():
    return ArmCollisionGate()


def drive(kin, gate, with_gate: bool):
    """PATH through a fresh servicer; [(response, accepted target joints after it, target pos)]."""
    arm = KinematicArm(HOME)
    srv = ArmServicer(arm, kin, HOME, 0.0, max_target_lead_mm=0.0,
                      joint_gate=gate.as_joint_gate() if with_gate else None)
    srv.stop()
    srv._latest_target_joints = HOME.copy()          # the post-Reset state
    srv._sync_target_from_joints(HOME)
    out = []
    for d in PATH:
        local = rotation_6d_to_matrix(srv._target_r6d).T @ (STEP * np.array(d))   # camera-local delta
        r = srv.SendCartesianDelta(arm_pb2.CartesianDelta(dx=local[0], dy=local[1], dz=local[2],
                                                          dr6d=[1.0, 0.0, 0.0, 0.0, 1.0, 0.0]), None)
        if r.success:
            arm.q = srv._latest_target_joints.copy()
        out.append((r, srv._latest_target_joints.copy(), srv._target_pos.copy()))
    return srv, out


def test_without_gate_the_ik_drives_the_gripette_into_the_column(kin, gate):
    """The scenario is real: unguarded, every command is accepted and the Gripette ends deep in the
    column (base_link / r_link7)."""
    _, out = drive(kin, gate, with_gate=False)
    assert all(r.success for r, _, _ in out)
    g = gate.gap(out[-1][1])
    assert g.dist < -0.02 and g.kind == "body" and set(g.pair) == {names.BASE_LINK, GRIPETTE_ROOT_BODY}


def test_gate_refuses_and_the_arm_holds(kin, gate, caplog):
    """Guarded: the first command whose solution comes within the margin of the column is refused
    ("blocked: body collision ... base_link / r_link7"), and so is every later one pushing on; the
    accepted target and the integrator do not move (the arm holds), every accepted solution clears
    the margin, and a command away from the column is accepted again (not frozen)."""
    with caplog.at_level(logging.ERROR, logger="gripette_core.arm_service"):
        srv, out = drive(kin, gate, with_gate=True)
    ok = [r.success for r, _, _ in out]
    first = ok.index(False)
    assert first > 58 and not any(ok[first:])                    # refused on the way into the column
    for r, _, _ in out[first:]:
        assert r.error.startswith("blocked: body collision")
        assert names.BASE_LINK in r.error and GRIPETTE_ROOT_BODY in r.error
    held_q, held_p = out[first - 1][1], out[first - 1][2]
    for _, q, p in out[first:]:
        np.testing.assert_array_equal(q, held_q)
        np.testing.assert_allclose(p, held_p, atol=1e-12)
    for _, q, _ in out[:first]:
        assert gate.gap(q).dist >= GATE_MARGIN
    assert "joint gate rejected the command" in caplog.text
    assert srv._interp_enabled and srv._ik_jump_violations == 0  # the gate does not latch the arm
    local = rotation_6d_to_matrix(srv._target_r6d).T @ (STEP * np.array([0.0, -1.0, 0.0]))
    back = srv.SendCartesianDelta(arm_pb2.CartesianDelta(dx=local[0], dy=local[1], dz=local[2],
                                                         dr6d=[1.0, 0.0, 0.0, 0.0, 1.0, 0.0]), None)
    assert back.success


def test_ik_solutions_respect_the_driver_limits(kin, gate):
    """Every solution the server accepted stays inside the driver-derived IK limits (the path runs
    r_arm_pitch and r_arm_roll onto them: -72 deg and the driver's -9 deg + 3)."""
    lo = np.array([v for _, v, _ in LIMITS])
    hi = np.array([v for _, _, v in LIMITS])
    _, out = drive(kin, gate, with_gate=False)
    Q = np.array([q for _, q, _ in out])
    assert np.all(Q >= lo - 1e-6) and np.all(Q <= hi + 1e-6)
    assert np.isclose(Q[:, 1].min(), np.radians(-6.0), atol=1e-4)        # r_arm_roll held at its limit


def to_column(srv, dist):
    """One command moving P `dist` m toward the column (base +y), orientation held."""
    local = rotation_6d_to_matrix(srv._target_r6d).T @ np.array([0.0, dist, 0.0])
    return srv.SendCartesianDelta(arm_pb2.CartesianDelta(dx=local[0], dy=local[1], dz=local[2],
                                                         dr6d=[1.0, 0.0, 0.0, 0.0, 1.0, 0.0]), None)


def at_column(kin, gate, back_m, **kw):
    """(servicer, arm) held at P x ~ 0, `back_m` m short of where the gate first refuses."""
    _, out = drive(kin, gate, with_gate=True)
    tf = kin.forward(out[-1][1])
    tf[1, 3] -= back_m
    q = kin.inverse(tf, current_joint_positions=out[-1][1])
    arm = KinematicArm(q)
    srv = ArmServicer(arm, kin, HOME, 0.0, max_target_lead_mm=0.0, joint_gate=gate.as_joint_gate(), **kw)
    srv.stop()
    srv._latest_target_joints, srv._current_cmd_joints = q.copy(), q.copy()
    srv._sync_target_from_joints(q)
    return srv, arm


@pytest.mark.parametrize("sag_mm", [2.0, 4.0, 8.0])
def test_an_arm_closer_than_its_target_cannot_walk_into_the_column(kin, gate, sag_mm):
    """The measured arm sits `sag_mm` nearer the column than its target (gravity sag, tracking
    error): each step in is then farther from the column than the MEASURED pose. It is still
    refused at the margin (before: every command accepted, the target 47 mm inside the column)."""
    srv, arm = at_column(kin, gate, 0.02)
    ok = []
    for _ in range(60):
        ok.append(to_column(srv, 0.002).success)
        held = srv._latest_target_joints
        assert gate.gap(held).dist >= GATE_MARGIN
        tf = kin.forward(held)
        tf[1, 3] += sag_mm / 1e3
        arm.q = kin.inverse(tf, current_joint_positions=held)
    assert ok[0] and not any(ok[-40:])
    assert to_column(srv, -0.002).success                        # and it can leave


@pytest.mark.parametrize("cmd_hz", [10, 30, 50])
@pytest.mark.parametrize("speed", [0.1, 0.2, 0.3, 0.5])
def test_the_ff2_command_stays_out_of_the_column(kin, gate, speed, cmd_hz):
    """The real server's default interpolator (ff2) feeds velocity forward: pushed at the column at
    speed, the command SENT to the motors, not only the accepted target, keeps most of the margin
    (before: down to 2.5 mm). Several phases of the approach vs the margin."""
    closest = np.inf
    for phase in range(4):
        now = [0.0]
        srv, arm = at_column(kin, gate, 0.08 + speed / cmd_hz * phase / 4, interp_hz=50.0, interp_mode="ff2",
                             clock=lambda: now[0])
        t_cmd = t_tick = 0.02
        while now[0] < 0.08 / speed + 0.6:
            now[0] = min(t_cmd, t_tick)
            if t_cmd <= t_tick:
                to_column(srv, speed / cmd_hz)
                t_cmd += 1.0 / cmd_hz
            else:
                srv._current_cmd_joints = srv._interp_next(srv._latest_target_joints, now[0])
                arm.q = srv._current_cmd_joints.copy()
                closest = min(closest, gate.gap(arm.q).dist)
                t_tick += 0.02
    assert closest >= MIN_COMMAND_GAP, f"{1e3 * closest:.1f} mm"
