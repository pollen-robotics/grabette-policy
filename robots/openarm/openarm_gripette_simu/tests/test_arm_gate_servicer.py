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
from scipy.spatial.transform import Rotation

from gripette_core.arm_service import ArmServicer
from gripette_core.proto import arm_pb2
from gripette_core.rotation import rotation_6d_to_matrix, rotation_matrix_to_6d
from openarm_gripette_model import names
from openarm_gripette_simu.collision_gate import (
    EXCLUDED_PAIRS,
    GATE_MARGIN,
    GRIPETTE_ROOT_BODY,
    SETPOINT_SLACK,
    ArmCollisionGate,
)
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


# --- every command sent (setpoint_gate), on pushes that are not aimed along one axis ---------------

LO = np.array([v for _, v, _ in LIMITS])
HI = np.array([v for _, _, v in LIMITS])


@pytest.fixture(scope="module")
def sent_gate():
    return ArmCollisionGate(margin=GATE_MARGIN - SETPOINT_SLACK)


def push(kin, gate, sent_gate, q0, v, w, mode="ff2", seconds=1.5):
    """Push from joints q0 at camera-local v (m/s), w (rad/s): 30 Hz commands, 50 Hz interpolator,
    perfect tracking. (servicer, arm, closest gap sent (m), number of refused commands)."""
    now = [0.0]
    arm = KinematicArm(q0)
    srv = ArmServicer(arm, kin, HOME, 0.0, max_target_lead_mm=0.0, joint_gate=gate.as_joint_gate(),
                      setpoint_gate=None if sent_gate is None else sent_gate.as_joint_gate(),
                      interp_hz=50.0, interp_mode=mode, clock=lambda: now[0])
    srv.stop()
    srv._latest_target_joints, srv._current_cmd_joints = arm.q.copy(), arm.q.copy()
    srv._sync_target_from_joints(arm.q)
    dp = np.array(v) / 30
    dr6d = rotation_matrix_to_6d(Rotation.from_rotvec(np.array(w) / 30).as_matrix()).tolist()
    t_cmd = t_tick = 0.02
    closest, refused = np.inf, 0
    while now[0] < seconds and srv._interp_enabled:
        now[0] = min(t_cmd, t_tick)
        if t_cmd <= t_tick:
            r = srv.SendCartesianDelta(arm_pb2.CartesianDelta(dx=dp[0], dy=dp[1], dz=dp[2], dr6d=dr6d), None)
            refused += r.error.startswith("blocked")
            t_cmd += 1 / 30
        else:
            srv._current_cmd_joints = srv._interp_next(srv._latest_target_joints, now[0])
            arm.q = srv._current_cmd_joints.copy()
            closest = min(closest, gate.gap(arm.q).dist)
            t_tick += 0.02
    return srv, arm, closest, refused


def random_pushes(n, seed):
    """Random pushes from random joints with a closing pair 10 to 40 mm apart (most of the workspace is
    farther from any obstacle than a push gets). The shoulder pairs are left out of this choice: their
    built-in clearance is always that small, whatever the arm does."""
    shoulder = [(names.link("r", "link1"), names.link("r", "link3")), (names.BASE_LINK, names.link("r", "link2"))]
    near = ArmCollisionGate(detect=0.04, exclude=(*EXCLUDED_PAIRS, *shoulder))
    gate = ArmCollisionGate()
    rng = np.random.default_rng(seed)
    while n:
        q0 = rng.uniform(0.9 * LO, 0.9 * HI)
        d, w = rng.normal(size=3), rng.normal(size=3)
        v, om = rng.uniform(0.1, 0.4), rng.uniform(0.0, 1.0)
        if gate.check(q0) is None and near.gap(q0).dist < near.detect:
            n -= 1
            yield q0, v * d / np.linalg.norm(d), om * w / np.linalg.norm(w)


@pytest.mark.parametrize("mode", ["ff2", "exp"])
def test_no_command_sent_on_random_pushes_enters_the_margin(kin, gate, sent_gate, mode):
    """Any direction, with rotation, from anywhere near an obstacle: what is sent to the motors, not
    only each accepted target, keeps the setpoint margin."""
    n_refused = 0
    for q0, v, w in random_pushes(30, seed=1):
        _, _, closest, refused = push(kin, gate, sent_gate, q0, v, w, mode)
        assert closest >= GATE_MARGIN - SETPOINT_SLACK - 1e-9, np.degrees(q0).round(1)
        n_refused += refused > 0
    assert n_refused >= 5                                        # the gate did have something to stop


def test_joints_lagging_differently_do_not_cut_through_the_column(kin, gate, sent_gate):
    """Found by review: every accepted target >= 10 mm clear, but joint 3 trailed its target by 14
    deg while the others ran ahead, and that mixed pose was inside the column (-2.5 mm)."""
    q0 = np.radians([-6.46, 73.596, -52.726, 88.013, 8.075, -4.125, -34.508])
    v, w = [-0.1666, -0.1181, -0.0901], [0.1836, 0.4881, -0.2222]
    assert push(kin, gate, None, q0, v, w)[2] < 0.0              # the scenario is real
    srv, arm, closest, _ = push(kin, gate, sent_gate, q0, v, w)
    assert closest >= GATE_MARGIN - SETPOINT_SLACK - 1e-9
    assert srv._setpoint_stops > 0


def test_reset_refuses_the_path_through_the_column(kin, gate, sent_gate, monkeypatch):
    """Found by review: a pose the gate can stop the arm in, from which the straight joint path home
    goes 77 mm deep into the arm's own column. Refused, nothing moves; from the column approach of
    this file the path is clear and Reset runs."""
    from gripette_core import arm_service
    monkeypatch.setattr(arm_service.time, "sleep", lambda s: None)
    sent = []

    class Arm(KinematicArm):
        def send_command_rad(self, q, v=None):
            sent.append(np.array(q))

    def reset(q0):
        sent.clear()
        srv = ArmServicer(Arm(q0), kin, HOME, 0.0, joint_gate=gate.as_joint_gate(),
                          setpoint_gate=sent_gate.as_joint_gate(), interp_hz=50.0)
        srv.stop()
        return srv.Reset(arm_pb2.ResetRequest(), None)

    r = reset(np.radians([-24, 14, -68, 37, -45, -9, 0]))
    assert not r.success and "Reset refused" in r.error and names.BASE_LINK in r.error and not sent
    _, out = drive(kin, gate, with_gate=True)
    assert reset(out[-1][1]).success
    assert len(sent) > 100 and min(gate.gap(q).dist for q in sent) >= GATE_MARGIN - SETPOINT_SLACK


def test_holding_inside_the_margin_does_not_freeze_the_arm(kin, gate):
    """The arm hand-placed 2 to 8 mm from the column, torque on, the client sending holds: held for
    good (before: frozen after 1 s)."""
    _, out = drive(kin, gate, with_gate=True)
    for into_mm in (2.0, 5.0, 8.0):
        tf = kin.forward(out[-1][1])
        tf[1, 3] += into_mm / 1e3 + 0.002
        q = kin.inverse(tf, current_joint_positions=out[-1][1])
        assert gate.gap(q).dist < GATE_MARGIN
        now = [0.0]
        srv = ArmServicer(KinematicArm(q), kin, HOME, 0.0, joint_gate=gate.as_joint_gate(), gate_latch_s=1.0,
                          clock=lambda: now[0])
        srv.stop()
        srv._latest_target_joints = q.copy()
        for _ in range(60):
            now[0] += 1 / 30
            assert to_column(srv, 0.0).success
        np.testing.assert_array_equal(srv._latest_target_joints, q)
        assert to_column(srv, -0.003).success                    # and it can leave
