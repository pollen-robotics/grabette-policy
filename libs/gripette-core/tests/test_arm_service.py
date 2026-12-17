"""Behavioural tests for the shared ArmServicer, with no hardware.

The real-arm server had no tests at all before this: every safety behaviour in
it (IK-jump watchdog, target-lead contact guard, reset ramp, torque gating)
was only ever exercised against a powered robot, which is the worst place to
discover a regression. A fake ArmInterface exercises all of it in-process.

Each test runs against BOTH arms — the 7-DoF OpenArm and the 6-DoF reBot —
because the whole reason this class is shared is that one policy must get
identical behaviour from either. A 6-DoF arm is the interesting case: it has
no null space, so the IK cannot trade orientation against position.

Skipped wholesale without placo or the model packages, i.e. in a base install.
"""

import threading
import time

import numpy as np
import pytest

pytest.importorskip("placo", reason="needs the [kinematics] extra")

from gripette_core.arm_service import ArmServicer  # noqa: E402
from gripette_core.kinematics import ArmSpec, Kinematics  # noqa: E402
from gripette_core.rotation import (rotation_6d_to_matrix,  # noqa: E402
                                    rotation_matrix_to_6d)


# --------------------------------------------------------------------------- #
# Arm specs under test
# --------------------------------------------------------------------------- #

def _openarm_spec():
    # THE OpenArm binding (side-prefixed names, the virtual control frame P
    # with its offset): exactly what the real and sim servers use, so this
    # test cannot drift from it (N2 review Minor 3).
    k = pytest.importorskip("openarm_gripette_simu.kinematics")
    hash(k.OPENARM_SPEC)        # frozen + tuples: hashable
    return k.OPENARM_SPEC, np.array([0.0, 0.0, 0.0, 1.57, 0.0, 0.0, 0.0])


def _rebot_spec():
    m = pytest.importorskip("rebot_gripette_model")
    # Home is NOT all-zeros: shoulder_lift and elbow_flex both start at 0, so
    # zero sits exactly on two hard stops. Pick a pose inside the envelope.
    return ArmSpec(
        model_dir=str(m.REBOT_B601RS_DIR),
        joint_names=("shoulder_pan", "shoulder_lift", "elbow_flex",
                     "wrist_flex", "wrist_yaw", "wrist_roll"),
        masked_dofs=("proximal", "distal"),
    ), np.deg2rad([0.0, 60.0, 60.0, 0.0, 0.0, 0.0])


ARMS = {"openarm_7dof": _openarm_spec, "rebot_6dof": _rebot_spec}


class FakeArm:
    """An ArmInterface that tracks perfectly, or refuses to move.

    `stalled=True` models the arm pressing into something: commands are
    accepted and ignored, which is exactly the condition the target-lead
    guard exists to detect.
    """

    def __init__(self, n, start=None):
        self._lock = threading.Lock()
        self.positions = np.zeros(n) if start is None else np.array(start, float)
        self.stalled = False
        self.torque = True
        self.commands = []
        self.torque_calls = []
        # A real driver may REFUSE to report a pose rather than invent one: the
        # reBot raises when a motor sent no feedback frame, because the plugin
        # would otherwise substitute 0.0 deg and zero is a hard stop on two of
        # its joints.
        self.read_fails = False
        # A PD-held arm under gravity settles BELOW its command: measured =
        # commanded - sag (rad, per joint). 0 = perfect tracking.
        self.sag = 0.0
        # Number of further successful writes before send_command_rad raises
        # (a bus error mid-ramp); None = never fail.
        self.fail_after = None

    def get_positions(self):
        with self._lock:
            if self.read_fails:
                raise RuntimeError("no feedback from ['elbow_flex']")
            return self.positions.copy()

    def send_command_rad(self, joint_angles_rad):
        with self._lock:
            if self.fail_after is not None:
                if self.fail_after <= 0:
                    raise OSError("simulated bus write failure")
                self.fail_after -= 1
            self.commands.append(np.asarray(joint_angles_rad).copy())
            if not self.stalled:
                self.positions = np.asarray(joint_angles_rad, float) - self.sag

    def set_torque(self, enable):
        with self._lock:
            self.torque = enable
            self.torque_calls.append(enable)


class FakeVelArm(FakeArm):
    """An arm that also takes a velocity reference (the OpenArm's MIT motors)."""

    def __init__(self, n, start=None):
        super().__init__(n, start)
        self.velocities = []

    def send_command_rad(self, joint_angles_rad, joint_vel_rad_s=None):
        super().send_command_rad(joint_angles_rad)
        with self._lock:
            self.velocities.append(None if joint_vel_rad_s is None else np.asarray(joint_vel_rad_s).copy())


@pytest.fixture(scope="session")
def kin_cache():
    """Build each arm's Kinematics once per session.

    Placo parses the URDF and every mesh it references on construction — 121
    of them for the reBot — which dominated the runtime of this file when it
    was per-test (4m18s for 34 tests). The solver carries per-instance state
    (the frame task target, the joint configuration), but every test below
    sets that state explicitly through the servicer before asserting on it,
    so sharing one instance per arm is safe here.
    """
    return {}


@pytest.fixture(params=list(ARMS), ids=list(ARMS))
def rig(request, kin_cache):
    """(servicer, fake arm, kinematics, home) for one arm, torn down cleanly."""
    spec, home = ARMS[request.param]()
    if request.param not in kin_cache:
        kin_cache[request.param] = Kinematics(spec)
    kin = kin_cache[request.param]
    arm = FakeArm(len(spec.joint_names), start=home)
    # interp_hz high so tests converge fast; alpha 1.0 = no lag, which keeps
    # the assertions about *logic* free of assertions about settling time.
    servicer = ArmServicer(arm, kin, home, start_time=0.0,
                           interp_hz=200.0, interp_alpha=1.0)
    yield servicer, arm, kin, home
    servicer.stop()


def _settle(seconds=0.25):
    time.sleep(seconds)


class _Ctx:
    """Minimal stand-in for a grpc ServicerContext (unused by this servicer)."""


# --------------------------------------------------------------------------- #
# Basics
# --------------------------------------------------------------------------- #

def test_get_arm_state_is_fk_of_measured_joints(rig):
    servicer, arm, kin, home = rig
    st = servicer.GetArmState(None, _Ctx())
    expected = kin.forward(arm.get_positions())
    assert np.allclose(st.joint_positions, arm.get_positions())
    assert st.x == pytest.approx(expected[0, 3], abs=1e-6)
    assert st.y == pytest.approx(expected[1, 3], abs=1e-6)
    assert st.z == pytest.approx(expected[2, 3], abs=1e-6)
    assert len(st.r6d) == 6


def test_joint_count_follows_the_arm(rig):
    """The servicer used to hardcode 7. A 6-DoF arm must report 6."""
    servicer, arm, kin, home = rig
    st = servicer.GetArmState(None, _Ctx())
    assert len(st.joint_positions) == len(kin.joint_names)


def test_ping_reports_uptime(rig):
    servicer, _, _, _ = rig
    assert servicer.Ping(None, _Ctx()).status == "ok"


def test_home_joints_length_is_validated(rig):
    """A home pose of the wrong length is a configuration bug; fail loudly."""
    _, arm, kin, _ = rig
    with pytest.raises(ValueError, match="home_joints"):
        ArmServicer(arm, kin, np.zeros(len(kin.joint_names) + 1), start_time=0.0)


# --------------------------------------------------------------------------- #
# Cartesian deltas
# --------------------------------------------------------------------------- #

class _Delta:
    def __init__(self, dx=0.0, dy=0.0, dz=0.0, dr6d=None):
        self.dx, self.dy, self.dz = dx, dy, dz
        self.dr6d = dr6d if dr6d is not None else rotation_matrix_to_6d(np.eye(3)).tolist()


def test_a_small_delta_moves_the_arm(rig):
    servicer, arm, kin, _ = rig
    before = kin.forward(arm.get_positions())[:3, 3].copy()
    resp = servicer.SendCartesianDelta(_Delta(dz=0.005), _Ctx())
    assert resp.success, resp.error
    _settle()
    after = kin.forward(arm.get_positions())[:3, 3]
    assert np.linalg.norm(after - before) > 1e-4, "arm did not move at all"


def test_dr6d_must_have_six_values(rig):
    servicer, _, _, _ = rig
    resp = servicer.SendCartesianDelta(_Delta(dr6d=[0.0, 0.0, 0.0]), _Ctx())
    assert not resp.success
    assert "6 values" in resp.error


def test_a_rejected_delta_is_rolled_back_not_leaked(rig):
    """A failed command must not leave its delta in the integrator."""
    servicer, _, _, _ = rig
    before = servicer._target_pos.copy()
    servicer.SendCartesianDelta(_Delta(dz=0.01, dr6d=[1.0, 2.0]), _Ctx())
    assert np.allclose(servicer._target_pos, before)


# --------------------------------------------------------------------------- #
# The guards — the reason this class is worth sharing rather than copying
# --------------------------------------------------------------------------- #

def test_target_lead_guard_rejects_when_the_arm_does_not_track(rig):
    """Arm stalled (in contact): the open-loop target must not run away."""
    servicer, arm, _, _ = rig
    arm.stalled = True
    errors = []
    for _ in range(12):
        r = servicer.SendCartesianDelta(_Delta(dz=0.02), _Ctx())
        if not r.success:
            errors.append(r.error)
    assert errors, "target marched ahead of a stalled arm with no complaint"
    assert any("lead" in e or "contact" in e for e in errors), errors


def test_contact_relaxes_the_target_to_the_measured_pose(rig):
    """>=3 lead trips in 8 commands = confirmed contact; press must release."""
    servicer, arm, kin, _ = rig
    arm.stalled = True
    saw_relax = False
    for _ in range(20):
        r = servicer.SendCartesianDelta(_Delta(dz=0.02), _Ctx())
        if not r.success and "relaxed" in r.error:
            saw_relax = True
            break
    assert saw_relax, "contact was never confirmed; press force would grow"
    measured_fk = kin.forward(arm.get_positions())
    assert np.allclose(servicer._target_pos, measured_fk[:3, 3], atol=1e-6)


def test_lead_reducing_commands_still_pass_under_contact(rig):
    """Retreats must always be accepted, or corrections look ignored."""
    servicer, arm, _, _ = rig
    arm.stalled = True
    for _ in range(6):
        servicer.SendCartesianDelta(_Delta(dz=0.02), _Ctx())
    arm.stalled = False
    r = servicer.SendCartesianDelta(_Delta(dz=-0.02), _Ctx())
    assert r.success or "lead" not in r.error, r.error


def test_ik_jump_watchdog_latches_and_freezes_motion(rig):
    """After the latch, commands are refused outright until Reset."""
    servicer, _, _, _ = rig
    servicer._interp_enabled = False      # the post-latch state
    r = servicer.SendCartesianDelta(_Delta(dz=0.001), _Ctx())
    assert not r.success
    assert "frozen" in r.error and "Reset" in r.error


# --------------------------------------------------------------------------- #
# Reset / torque
# --------------------------------------------------------------------------- #

class _ResetReq:
    def __init__(self, joint_positions=()):
        self.joint_positions = list(joint_positions)


def test_reset_ramps_to_home_and_rearms_the_watchdog(rig):
    servicer, arm, _, home = rig
    servicer._interp_enabled = False
    servicer._ik_jump_violations = 99
    resp = servicer.Reset(_ResetReq(), _Ctx())
    assert resp.success, resp.error
    assert np.allclose(arm.get_positions(), home, atol=1e-6)
    assert servicer._ik_jump_violations == 0
    assert servicer._interp_enabled


def test_reset_accepts_an_explicit_pose_of_the_right_length(rig):
    servicer, arm, kin, home = rig
    want = home + np.deg2rad(2.0)
    resp = servicer.Reset(_ResetReq(want.tolist()), _Ctx())
    assert resp.success
    assert np.allclose(arm.get_positions(), want, atol=1e-6)


@pytest.mark.parametrize("extra", [-1, +1, -5], ids=["n-1", "n+1", "n-5"])
def test_reset_with_a_wrong_length_pose_is_refused(rig, extra):
    """RA-16: a wrong-length pose (e.g. 7 values sent to the 6-DoF arm) must
    be applied neither blindly NOR silently replaced by home: the client asked
    for somewhere else. Refuse it, and do not move the arm at all."""
    servicer, arm, kin, home = rig
    wrong = [0.1] * (len(kin.joint_names) + extra)
    resp = servicer.Reset(_ResetReq(wrong), _Ctx())
    assert not resp.success
    assert "0 (home)" in resp.error
    assert arm.commands == []
    assert servicer._interp_enabled  # nothing was paused either


@pytest.fixture
def fast_reset(monkeypatch):
    """Shorten the Reset ramp so tests don't sleep 3 s (10 steps at 50 Hz)."""
    from gripette_core import arm_service
    monkeypatch.setattr(arm_service, "RESET_DURATION_S", 0.2)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_reset_rejects_non_finite_joints(rig, fast_reset, bad):
    """RA-1: refused before any motor write. Both drivers' joint-limit clip,
    `max(lo, min(hi, nan))`, returns `hi`, so NaN used to ramp every joint to
    its UPPER limit while Reset reported success."""
    servicer, arm, _, home = rig
    q = home.copy()
    q[1] = bad
    resp = servicer.Reset(_ResetReq(q.tolist()), _Ctx())
    assert not resp.success
    assert arm.commands == []


@pytest.mark.parametrize("latched_before", [False, True])
def test_failed_reset_keeps_motion_frozen(rig, fast_reset, latched_before):
    """RA-3: a Reset that fails mid-ramp (bus error) used to re-enable the
    interpolator unconditionally in a `finally:` while the targets were only
    re-synced on success, so the interpolator drove the arm BACK to the stale
    pre-Reset target, and a latched IK-jump watchdog was silently cleared."""
    servicer, arm, _, home = rig
    stale = home.copy()
    stale[0] += 0.3
    with arm._lock:
        arm.positions = stale.copy()
    servicer._current_cmd_joints = stale.copy()
    servicer._latest_target_joints = stale.copy()
    if latched_before:
        servicer._interp_enabled = False  # IK-jump watchdog latch

    goal = stale.copy()
    goal[0] -= 0.8
    arm.fail_after = 3  # ramp dies after 3 writes
    resp = servicer.Reset(_ResetReq(goal.tolist()), _Ctx())
    assert not resp.success
    assert not servicer._interp_enabled

    # The interpolator must not resume streaming toward the stale target.
    arm.fail_after = None
    q_stopped = arm.get_positions()
    n = len(arm.commands)
    _settle(0.15)
    assert len(arm.commands) == n
    assert np.allclose(arm.get_positions(), q_stopped)


def test_torque_off_preempts_reset(rig, monkeypatch):
    """RA-2: SetTorque(False) is the client-side e-stop (2 s client timeout).
    Reset used to hold _cmd_lock through its whole 3 s ramp, so the torque-off
    blocked until the ramp finished and the client timed out."""
    from gripette_core import arm_service
    monkeypatch.setattr(arm_service, "RESET_DURATION_S", 2.0)
    servicer, arm, _, home = rig
    result = {}
    th = threading.Thread(
        target=lambda: result.setdefault(
            "r", servicer.Reset(_ResetReq((home + 0.2).tolist()), _Ctx())))
    th.start()
    _settle(0.2)
    assert th.is_alive() and arm.commands, "ramp not in progress"

    t0 = time.monotonic()
    resp = servicer.SetTorque(type("R", (), {"enable": False})(), _Ctx())
    latency = time.monotonic() - t0
    n_at_off = len(arm.commands)
    th.join(timeout=3.0)

    assert resp.success
    assert latency < 0.15, f"torque-off waited {latency:.2f}s for the Reset ramp"
    assert arm.torque_calls == [False]
    assert len(arm.commands) <= n_at_off + 1  # ramp stopped
    assert not result["r"].success  # the aborted Reset reports failure
    assert not servicer._interp_enabled  # and does not re-arm the interpolator


def test_reset_ramps_rather_than_jumping(rig):
    """A single large step to home would be violent on a real arm."""
    servicer, arm, _, home = rig
    far = home + np.deg2rad(20.0)
    servicer.Reset(_ResetReq(far.tolist()), _Ctx())
    arm.commands.clear()
    servicer.Reset(_ResetReq(home.tolist()), _Ctx())
    steps = [c for c in arm.commands]
    assert len(steps) > 50, f"reset issued only {len(steps)} commands"
    biggest = max(float(np.max(np.abs(b - a))) for a, b in zip(steps, steps[1:]))
    assert biggest < np.deg2rad(5.0), f"reset step of {np.rad2deg(biggest):.1f} deg"


def test_reset_targets_the_commanded_pose_not_the_sagged_one(rig):
    """After Reset the Cartesian target is FK(commanded home), not FK(measured):
    otherwise a zero delta lowers the joint command by the sag and the arm sags
    a second time (seen on the real OpenArm: ~8 mm in z at the episode start)."""
    servicer, arm, kin, home = rig
    arm.sag = np.deg2rad(1.0)
    resp = servicer.Reset(_ResetReq(), _Ctx())
    assert resp.success, resp.error
    assert np.allclose(servicer._target_pos, kin.forward(home)[:3, 3], atol=1e-9)
    resp = servicer.SendCartesianDelta(_Delta(), _Ctx())          # hold
    assert resp.success, resp.error
    assert np.abs(servicer._latest_target_joints - home).max() < np.deg2rad(0.1), \
        "a hold after Reset moved the joint command (double sag)"


def test_set_torque_false_stops_commanding(rig):
    servicer, arm, _, _ = rig
    assert servicer.SetTorque(type("R", (), {"enable": False})(), _Ctx()).success
    assert arm.torque is False
    assert servicer._latest_target_joints is None
    arm.commands.clear()
    _settle(0.15)
    assert not arm.commands, "kept streaming commands after torque off"


def test_set_torque_true_holds_the_current_pose(rig):
    """A hand-placed arm must stay where it was put, not sag or snap."""
    servicer, arm, _, _ = rig
    servicer.SetTorque(type("R", (), {"enable": False})(), _Ctx())
    moved = arm.get_positions() + np.deg2rad(3.0)
    with arm._lock:
        arm.positions = moved.copy()
    servicer.SetTorque(type("R", (), {"enable": True})(), _Ctx())
    assert arm.torque is True
    assert np.allclose(servicer._latest_target_joints, moved, atol=1e-9)
    _settle()
    assert np.allclose(arm.get_positions(), moved, atol=1e-3)


# --------------------------------------------------------------------------- #
# A driver that refuses to report a pose
# --------------------------------------------------------------------------- #

def test_the_interp_thread_survives_a_failing_read(rig):
    """A raising get_positions() must skip a tick, not kill the interpolator.

    The seeding read sits in the interp loop, and nothing joins that thread —
    so an escaping exception would stop the arm being driven with no error
    surfacing anywhere. This could not happen while drivers substituted 0.0 for
    a missing reading; it can now that the reBot refuses to, which is why the
    read belongs inside the loop's try.
    """
    servicer, arm, _, _ = rig
    servicer.SetTorque(type("R", (), {"enable": True})(), _Ctx())
    assert servicer._interp_thread.is_alive()

    # Force the loop back through its seeding path, then break the read.
    arm.read_fails = True
    servicer._current_cmd_joints = None
    _settle(0.15)
    assert servicer._interp_thread.is_alive(), "interp thread died on a failed read"
    arm.commands.clear()
    _settle(0.1)
    assert not arm.commands, "commanded a pose while unable to read one"

    # And it recovers once feedback returns, rather than needing a restart.
    arm.read_fails = False
    _settle(0.2)
    assert arm.commands, "interpolator never resumed after the read recovered"


# --------------------------------------------------------------------------- #
# Interpolator modes (exp default, ff2 = 2nd order + velocity feedforward)
# --------------------------------------------------------------------------- #

def _publish(s, target, t):
    """What SendCartesianDelta hands the interpolator: (target, stamp), then the slot."""
    target = np.array(target, float)
    s._latest_target_stamped = (target, t)
    s._latest_target_joints = target


def _drive(mode, kin, home, ref, seconds, cmd_hz=30.0, tick_hz=50.0, arrivals=None, hook=None):
    """Run the servicer's interpolator tick (no thread, no IK) on a fake clock:
    IK targets ref(t) arrive at cmd_hz (or `arrivals`: [(arrival time, planned
    time)]), ticks at tick_hz. A target equal to the previous one is re-sent as a
    new array with the same values (a policy hold). hook(s, t) runs before each
    tick. Returns (tick times, commands, reference at the tick times, last
    accepted target at the tick times)."""
    now = [0.0]
    arm = FakeArm(len(home), start=home)
    s = ArmServicer(arm, kin, home, start_time=0.0, interp_hz=tick_hz, interp_mode=mode,
                    clock=lambda: now[0])
    s.stop()                                        # tick here, deterministically
    s._current_cmd_joints = np.array(home, float)
    if arrivals is None:
        arrivals = [(k / cmd_hz, k / cmd_hz) for k in range(int(seconds * cmd_hz) + 1)]
    ts, cmds, refs, tgts = [], [], [], []
    i, t, dt = 0, 0.0, 1.0 / tick_hz
    while t < seconds:
        while i < len(arrivals) and arrivals[i][0] <= t + 1e-9:
            now[0] = arrivals[i][0]
            _publish(s, ref(arrivals[i][1]), s._clock())
            i += 1
        now[0] = t
        if hook is not None:
            hook(s, t)
        s._current_cmd_joints = s._interp_next(s._latest_target_joints, t)
        ts.append(t), cmds.append(s._current_cmd_joints.copy()), refs.append(np.array(ref(t), float))
        tgts.append(s._latest_target_joints.copy())
        t += dt
    return np.array(ts), np.array(cmds), np.array(refs), np.array(tgts)


def test_interp_mode_default_and_validation(rig):
    servicer, arm, kin, home = rig
    assert servicer._interp_mode == "exp"
    with pytest.raises(ValueError, match="interp_mode"):
        ArmServicer(arm, kin, home, start_time=0.0, interp_mode="bogus")


def test_ff2_has_no_lag_on_a_ramp(rig):
    """A constant-velocity target: ff2 tracks it to within one tick (it leads by
    at most one 20 ms tick); the exp filter trails it by ~v (1 - a) / (a hz)."""
    _, _, kin, home = rig
    v = 0.3                                          # rad/s on every joint
    ref = lambda t: home + v * t                     # noqa: E731
    ts, cmd, r, _ = _drive("ff2", kin, home, ref, 1.5)
    late = ts > 0.8
    err = np.abs(cmd[late] - r[late]).max()
    assert err <= v * 0.02 + 1e-3, f"ff2 ramp error {err:.4f} rad"
    ts, cmd, r, _ = _drive("exp", kin, home, ref, 1.5)
    lag = np.abs(cmd[ts > 0.8] - r[ts > 0.8]).min()
    assert lag > 0.5 * v * 0.7 / (0.3 * 50.0), "the exp filter should lag (sanity of the harness)"


def test_ff2_step_overshoot_is_bounded(rig):
    """A step held afterwards: ff2 settles on it with < 5 % overshoot."""
    _, _, kin, home = rig
    step = 0.1
    ref = lambda t: home + (step if t >= 0.1 else 0.0)   # noqa: E731
    ts, cmd, r, _ = _drive("ff2", kin, home, ref, 1.5)
    over = (cmd - home).max() - step
    assert over < 0.05 * step, f"overshoot {over / step:.1%}"
    assert np.abs(cmd[-1] - r[-1]).max() < 1e-3, "did not settle on the step"


def test_ff2_restarts_at_rest_after_a_reseed(rig):
    """Reset / torque-on / a sim reseed _current_cmd_joints: ff2 must forget its
    velocity (no carried-over motion from before the reseed)."""
    _, _, kin, home = rig
    ref = lambda t: home + 0.3 * t                   # noqa: E731
    now = [0.0]
    s = ArmServicer(FakeArm(len(home), start=home), kin, home, start_time=0.0, interp_hz=50.0,
                    interp_mode="ff2", clock=lambda: now[0])
    s.stop()
    s._current_cmd_joints = np.array(home, float)
    for k in range(30):                              # get it moving
        now[0] = k / 50.0
        _publish(s, ref(now[0]), now[0])
        s._current_cmd_joints = s._interp_next(s._latest_target_joints, now[0])
    assert np.abs(s._ff_cmd_vel).max() > 0.1
    hold = np.array(home, float) + 1.0
    s._current_cmd_joints = hold.copy()              # reseed (as Reset does) ...
    s._latest_target_joints = hold.copy()            # ... with the target on the pose
    nxt = s._interp_next(s._latest_target_joints, now[0] + 0.02)
    assert np.allclose(nxt, hold, atol=1e-9), "moved after a reseed onto a held pose"


# --- ff2 robustness (Task 34 review: C1 burst, I1 stall / rejection, I2 jump, I3 rate, M8 hold) ---

def _lead(cmd, tgts, v_sign=1.0):
    """How far the command runs ahead of the last accepted target, in the motion's direction."""
    return float(((cmd - tgts) * v_sign).max())


def test_ff2_catch_up_burst_does_not_lunge(rig):
    """The client stalls 0.19 s, then sends the overdue commands 2 ms apart
    (evaluate.py's Executor): the command must not run ahead of the last
    accepted target by more than FF2_MAX_LEAD_RAD, nor spike its speed."""
    from gripette_core.arm_service import FF2_MAX_LEAD_RAD
    _, _, kin, home = rig
    v, P = 0.5, 1.0 / 30.0
    ref = lambda t: home + v * t                     # noqa: E731
    arr, late, j = [], 30 * P + 0.19, 0
    for k in range(90):
        a = k * P
        if k >= 30 and a < late + 0.002 * j:         # due during the stall: back-to-back after it
            a = late + 0.002 * j
            j += 1
        arr.append((a, k * P))
    ts, cmd, _, tgts = _drive("ff2", kin, home, ref, 3.0, arrivals=arr)
    assert _lead(cmd, tgts) <= FF2_MAX_LEAD_RAD + 1e-9, f"lunged {_lead(cmd, tgts):.4f} rad past the target"
    peak = np.abs(np.diff(cmd, axis=0) * 50.0).max()
    assert peak < 3.0 * v, f"command speed spiked to {peak:.2f} rad/s on a {v} rad/s plan"


def test_ff2_settles_at_the_target_when_commands_stop(rig):
    """A ramp, then no more commands (stop, underrun, client gone): the setpoint
    must end AT the last target, not 0.1 v past it."""
    _, _, kin, home = rig
    v, P = 0.5, 1.0 / 30.0
    ref = lambda t: home + v * min(t, 1.0)           # noqa: E731
    arr = [(k * P, k * P) for k in range(31)]        # the last command at t = 1.0 s
    ts, cmd, _, tgts = _drive("ff2", kin, home, ref, 2.5, arrivals=arr)
    assert np.abs(cmd[-1] - tgts[-1]).max() < 1e-3, f"holds {np.abs(cmd[-1] - tgts[-1]).max():.4f} rad off"


def test_ff2_rejection_stops_the_feedforward(rig):
    """A rejected command (here a malformed one; every guard returns through the
    same path) must not leave ff2 extrapolating past the last accepted target."""
    _, _, kin, home = rig
    v = 0.5
    ref = lambda t: home + v * t                     # noqa: E731
    rejected, vel_after = [], []

    def hook(s, t):                                  # from 0.6 s, the next command is rejected
        if rejected and not vel_after:
            vel_after.append(s._ff_vel_est.copy())   # state after the first tick that saw it
        if t >= 0.6 and not rejected:
            assert np.abs(s._ff_vel_est).max() > 0.1, "not moving before the rejection (harness)"
            resp = s.SendCartesianDelta(_Delta(dr6d=[0.0, 0.0, 0.0]), _Ctx())
            assert not resp.success
            rejected.append(t)
    P = 1.0 / 30.0
    arr = [(k * P, k * P) for k in range(int(0.6 / P) + 1)]
    ts, cmd, _, tgts = _drive("ff2", kin, home, ref, 1.6, arrivals=arr, hook=hook)
    assert np.all(vel_after[0] == 0.0), "the feedforward survived a rejection"
    after = ts >= rejected[0] + 0.1
    assert np.abs(cmd[after][-1] - tgts[-1]).max() < 1e-3, "did not settle at the last accepted target"
    from gripette_core.arm_service import FF2_MAX_LEAD_RAD
    assert _lead(cmd, tgts) <= FF2_MAX_LEAD_RAD + 1e-9


def test_ff2_does_not_feed_a_jump_forward(rig):
    """An ACT-chunk-seam-like jump (0.05 rad in one command) inside a slow
    0.05 rad/s motion: the command must not overshoot the planned path by more
    than 10 % of the jump (it was 36 % before the median estimate)."""
    _, _, kin, home = rig
    P = 1.0 / 30.0
    ref = lambda t: home + 0.05 * t + (0.05 if t >= 30 * P - 1e-9 else 0.0)   # noqa: E731
    ts, cmd, r, _ = _drive("ff2", kin, home, ref, 3.0)
    sel = (ts > 1.0) & (ts < 1.6)
    over = (cmd[sel] - r[sel]).max()
    assert over < 0.1 * 0.05, f"overshoot {over:.4f} rad past the plan after the jump"


def test_ff2_hold_tolerance_absorbs_ik_noise(rig):
    """A step, then a hold re-solved with float noise (< FF2_HOLD_EPS_RAD): still
    no overshoot from a velocity built on noise."""
    _, _, kin, home = rig
    rng = np.random.default_rng(0)
    step = 0.1
    noise = {}

    def ref(t):
        if t < 0.1:
            return home
        k = round(t * 30)
        if k not in noise:
            noise[k] = rng.uniform(-1e-4, 1e-4, len(home))
        return home + step + noise[k]
    ts, cmd, _, _ = _drive("ff2", kin, home, ref, 1.5)
    over = (cmd - home).max() - step
    assert over < 0.05 * step, f"overshoot {over / step:.1%} with a noisy hold"


def test_ff2_refuses_a_slow_interpolator(rig):
    """ff2's semi-implicit Euler goes unstable near 18 Hz: refuse below FF2_MIN_HZ;
    exp is not affected."""
    from gripette_core.arm_service import FF2_MIN_HZ
    _, arm, kin, home = rig
    with pytest.raises(ValueError, match="interp_hz"):
        ArmServicer(arm, kin, home, start_time=0.0, interp_hz=FF2_MIN_HZ - 5.0, interp_mode="ff2")
    for mode in ("ff2", "exp"):
        ArmServicer(arm, kin, home, start_time=0.0, interp_hz=FF2_MIN_HZ, interp_mode=mode).stop()
    ArmServicer(arm, kin, home, start_time=0.0, interp_hz=15.0, interp_mode="exp").stop()
    ts, cmd, r, _ = _drive("ff2", kin, home, lambda t: home + (0.1 if t >= 0.1 else 0.0), 3.0,
                           tick_hz=FF2_MIN_HZ)
    assert np.abs(cmd[-1] - r[-1]).max() < 1e-3 and np.abs(cmd).max() < np.abs(home).max() + 0.2, \
        "unstable at the minimum rate"


def test_exp_is_the_unchanged_alpha_formula(rig):
    """Golden check of the default path: one exp tick is cur + alpha (target - cur)."""
    _, _, kin, home = rig
    s = ArmServicer(FakeArm(len(home), start=home), kin, home, start_time=0.0, interp_alpha=0.3)
    s.stop()
    cur, tgt = np.array(home, float), np.array(home, float) + 0.1
    s._current_cmd_joints = cur
    assert np.array_equal(s._interp_next(tgt, 0.0), cur + 0.3 * (tgt - cur))


@pytest.mark.parametrize("cmd_hz", [10.0, 30.0, 50.0])
def test_ff2_beats_exp_at_any_client_rate(rig, cmd_hz):
    """The command period is measured (review N1): at 10, 30 and 50 Hz client
    rates ff2 tracks a 0.5 rad/s ramp with no more error than exp, and its burst
    / stop / jump guarantees still hold."""
    from gripette_core.arm_service import FF2_MAX_LEAD_RAD
    _, _, kin, home = rig
    v, P = 0.5, 1.0 / cmd_hz
    ref = lambda t: home + v * t                     # noqa: E731
    errs = {}
    for mode in ("exp", "ff2"):
        ts, cmd, r, _ = _drive(mode, kin, home, ref, 2.5, cmd_hz=cmd_hz)
        late = ts > 1.2
        errs[mode] = np.abs(cmd[late] - r[late]).mean()
    assert errs["ff2"] <= errs["exp"], f"{cmd_hz} Hz: ff2 error {errs['ff2']:.4f} > exp {errs['exp']:.4f}"
    # burst: a 0.19 s stall, then the overdue commands 2 ms apart
    arr, late_t, j = [], 1.0 + 0.19, 0
    for k in range(int(2.5 * cmd_hz)):
        a = k * P
        if 1.0 <= a < late_t + 0.002 * j:
            a = late_t + 0.002 * j
            j += 1
        arr.append((a, k * P))
    ts, cmd, _, tgts = _drive("ff2", kin, home, ref, 2.5, arrivals=arr)
    assert _lead(cmd, tgts) <= FF2_MAX_LEAD_RAD + 1e-9
    # stop: commands end at 1.0 s -> settles at the last target
    stop = lambda t: home + v * min(t, 1.0)          # noqa: E731
    ts, cmd, _, tgts = _drive("ff2", kin, home, stop, 2.5,
                              arrivals=[(k * P, k * P) for k in range(int(cmd_hz) + 1)])
    assert np.abs(cmd[-1] - tgts[-1]).max() < 1e-3
    # jump: 0.05 rad inside a 0.05 rad/s motion
    jump = lambda t: home + 0.05 * t + (0.05 if t >= 1.0 - 1e-9 else 0.0)   # noqa: E731
    ts, cmd, r, _ = _drive("ff2", kin, home, jump, 2.5, cmd_hz=cmd_hz)
    sel = (ts > 1.0) & (ts < 1.8)
    assert (cmd[sel] - r[sel]).max() < 0.1 * 0.05


def test_ff2_measures_the_command_period(rig):
    """The period estimate follows the client's rate (running median, bounded)."""
    from gripette_core.arm_service import FF2_DEFAULT_PERIOD_S
    _, _, kin, home = rig
    for cmd_hz in (10.0, 50.0):
        now = [0.0]
        s = ArmServicer(FakeArm(len(home), start=home), kin, home, start_time=0.0, interp_hz=50.0,
                        interp_mode="ff2", clock=lambda: now[0])
        s.stop()
        s._current_cmd_joints = np.array(home, float)
        assert s._ff_command_period() == FF2_DEFAULT_PERIOD_S
        for k in range(12):
            now[0] = k / cmd_hz
            _publish(s, home + 0.01 * k, now[0])
            s._current_cmd_joints = s._interp_next(s._latest_target_joints, now[0])
        assert s._ff_command_period() == pytest.approx(1.0 / cmd_hz, rel=1e-6)


def test_ff2_lead_guard_rejection_stops_the_feedforward(rig):
    """A real target-lead rejection (stalled arm) through SendCartesianDelta sets
    the halt: the next tick has no feedforward (review N5)."""
    _, _, kin, home = rig
    now = [0.0]
    arm = FakeArm(len(home), start=home)
    s = ArmServicer(arm, kin, home, start_time=0.0, interp_hz=50.0, interp_mode="ff2", clock=lambda: now[0])
    s.stop()
    s._current_cmd_joints = np.array(home, float)
    s._ff_vel_est = np.full(len(home), 0.3)          # as if moving
    s._ff_cmd_vel = np.zeros(len(home))
    s._ff_written = s._current_cmd_joints
    arm.stalled = True
    errors = []
    for _ in range(12):
        r = s.SendCartesianDelta(_Delta(dz=0.02), _Ctx())
        if not r.success:
            errors.append(r.error)
            break
    assert errors and ("lead" in errors[0] or "contact" in errors[0]), errors
    assert s._ff_halt
    s._interp_next(s._latest_target_joints, now[0])
    assert np.all(s._ff_vel_est == 0.0)


# --------------------------------------------------------------------------- #
# Motor velocity feedforward (motor_vel_ff)
# --------------------------------------------------------------------------- #

def _ramp_ticks(mode, kin, home, motor_vel_ff, arm_cls=FakeVelArm, v=0.3, seconds=1.0):
    """Tick the servicer (no thread) on a fake clock while IK targets ramp at v
    rad/s, 30 Hz commands, 50 Hz ticks. Returns (arm, tick times)."""
    now = [0.0]
    arm = arm_cls(len(home), start=home)
    s = ArmServicer(arm, kin, home, start_time=0.0, interp_hz=50.0, interp_mode=mode,
                    clock=lambda: now[0], motor_vel_ff=motor_vel_ff)
    s.stop()
    s._current_cmd_joints = np.array(home, float)
    ts, k, t = [], 0, 0.0
    while t < seconds:
        while k / 30.0 <= t + 1e-9:
            now[0] = k / 30.0
            _publish(s, home + v * k / 30.0, now[0])
            k += 1
        now[0] = t
        s._tick()
        ts.append(t)
        t += 1.0 / 50.0
    return arm, np.array(ts)


@pytest.mark.parametrize("mode", ["ff2", "exp"])
def test_motor_vel_ff_sends_the_command_velocity(rig, mode):
    """On a ramp the velocity sent with each command settles at the ramp's speed,
    on every joint: tick by tick with ff2 (smooth), on average with exp (30 Hz
    targets into 50 Hz ticks make its command velocity ripple, ~+-25 %)."""
    _, _, kin, home = rig
    v = 0.3
    arm, ts = _ramp_ticks(mode, kin, home, motor_vel_ff=True, v=v)
    assert all(vel is not None for vel in arm.velocities)
    late = np.stack([vel for vel, t in zip(arm.velocities, ts) if t > 0.6])
    assert np.abs(late.mean(0) - v).max() < 0.1 * v, f"{mode}: mean sent velocity {late.mean():.3f}"
    if mode == "ff2":
        assert np.abs(late - v).max() < 0.1 * v, f"ff2: sent velocities {late.min():.3f}..{late.max():.3f}"


def test_motor_vel_ff_off_keeps_the_one_argument_call(rig):
    """Off (the default): arms that only take positions keep working unchanged."""
    _, _, kin, home = rig
    arm, _ = _ramp_ticks("ff2", kin, home, motor_vel_ff=False, arm_cls=FakeArm)
    assert len(arm.commands) > 10


# --------------------------------------------------------------------------- #
# Joint-gate latch (gate_latch_s)
# --------------------------------------------------------------------------- #

@pytest.fixture
def gated(rig):
    """(servicer, fake clock, gate switch): a joint gate that refuses while `block[0]` is True,
    the latch at 1 s, time from a settable clock (the arrival stamp of each command)."""
    rig[0].stop()                                            # one servicer drives the fake arm
    _, arm, kin, home = rig
    now, block = [0.0], [False]
    srv = ArmServicer(arm, kin, home, start_time=0.0, interp_hz=200.0, interp_alpha=1.0,
                      joint_gate=lambda q, held: "body collision 3.0 mm < 10 mm: base / gripper" if block[0] else None,
                      gate_latch_s=1.0, clock=lambda: now[0])
    yield srv, now, block
    srv.stop()


def _send_at(srv, now, t):
    now[0] = t
    return srv.SendCartesianDelta(_Delta(dz=0.0005), _Ctx())


def test_gate_rejections_latch_after_one_second(gated):
    """Refused continuously for >= 1 s: the arm latches as the IK-jump freeze does (interpolator off,
    every later command refused until Reset), with a 'frozen' error naming the gate and the pair."""
    srv, now, block = gated
    block[0] = True
    for t in np.arange(0.0, 1.0, 0.1):                       # 0.0 .. 0.9 s: refused, not latched
        r = _send_at(srv, now, t)
        assert not r.success and r.error.startswith("blocked:") and srv._interp_enabled
    r = _send_at(srv, now, 1.0)
    assert not r.success and "frozen" in r.error and "collision gate" in r.error and "base / gripper" in r.error
    assert not srv._interp_enabled
    block[0] = False                                         # even a now-clear command: refused
    r = _send_at(srv, now, 1.1)
    assert not r.success and "frozen" in r.error and "collision gate" in r.error and "Reset" in r.error


def test_an_accepted_command_resets_the_gate_timer(gated):
    srv, now, block = gated
    block[0] = True
    for t in (0.0, 0.5, 0.9):
        assert not _send_at(srv, now, t).success
    block[0] = False
    assert _send_at(srv, now, 0.95).success                  # accepted: the timer restarts
    block[0] = True
    for t in (1.0, 1.5, 1.9):
        r = _send_at(srv, now, t)
        assert not r.success and r.error.startswith("blocked:")
    assert srv._interp_enabled
    assert "frozen" in _send_at(srv, now, 2.0).error         # 1.0 s after the first refusal


def test_reset_clears_the_gate_latch(gated):
    srv, now, block = gated
    block[0] = True
    for t in (0.0, 0.5, 1.0):
        _send_at(srv, now, t)
    assert not srv._interp_enabled
    block[0] = False
    assert srv.Reset(_ResetReq(), _Ctx()).success and srv._interp_enabled
    assert _send_at(srv, now, 5.0).success
    block[0] = True                                          # a fresh timer: no latch at once
    r = _send_at(srv, now, 5.1)
    assert not r.success and r.error.startswith("blocked:")


def test_gate_latch_off_by_default(rig):
    """gate_latch_s <= 0 (the default): refusals never latch (other arms unchanged)."""
    rig[0].stop()
    _, arm, kin, home = rig
    now = [0.0]
    srv = ArmServicer(arm, kin, home, start_time=0.0, interp_hz=200.0, interp_alpha=1.0,
                      joint_gate=lambda q, held: "blocked pose", clock=lambda: now[0])
    try:
        for t in range(5):
            r = _send_at(srv, now, float(t))
            assert r.error.startswith("blocked:")
        assert srv._interp_enabled
    finally:
        srv.stop()


def test_the_interp_tick_reads_the_command_slot_once(rig, caplog):
    """RA-12: SetTorque(False) sets `_current_cmd_joints = None` from another
    thread. A tick that re-reads the attribute between its None-check and the
    arithmetic then does `None + ...` and skips. Simulated deterministically
    with a slot that reads back None on every second access: a tick taking ONE
    local copy is immune; one that reads it three times always trips."""
    _, arm, kin, home = rig

    class _RacySlot(ArmServicer):
        @property
        def _current_cmd_joints(self):
            self._slot_reads = getattr(self, "_slot_reads", 0) + 1
            return None if self._slot_reads % 2 == 0 else self._slot

        @_current_cmd_joints.setter
        def _current_cmd_joints(self, value):
            self._slot = value

    servicer = _RacySlot(arm, kin, home, start_time=0.0,
                         interp_hz=200.0, interp_alpha=1.0)
    try:
        caplog.set_level("WARNING", logger="gripette_core.arm_service")
        servicer._current_cmd_joints = home.copy()
        servicer._latest_target_joints = home.copy()
        _settle(0.1)
        assert arm.commands, "interpolator sent nothing"
        skipped = [r for r in caplog.records if "Interp tick skipped" in r.getMessage()]
        assert not skipped, skipped[0].getMessage()
    finally:
        servicer.stop()


# --------------------------------------------------------------------------- #
# IK-jump watchdog edge cases
# --------------------------------------------------------------------------- #

class _JumpKin:
    """Real FK, but IK always returns a fixed (branch-flipped) solution."""

    def __init__(self, kin, solution):
        self._kin = kin
        self.joint_names = kin.joint_names
        self.solution = np.asarray(solution, dtype=float)

    def forward(self, q):
        return self._kin.forward(q)

    def inverse(self, target_tf, current_joint_positions=None):
        return self.solution.copy()


def _flip(q):
    """`q` with a 60 deg jump on the last (wrist) joint: a typical singular
    branch flip."""
    out = np.array(q, dtype=float)
    out[-1] += np.deg2rad(60.0)
    return out


def test_first_command_is_jump_guarded(rig):
    """RA-4: the watchdog compared against _latest_target_joints, which is
    None until the first ACCEPTED command, so the very first command after
    startup (or torque-off) could flip a branch unchecked."""
    servicer, arm, kin, _ = rig
    assert servicer._latest_target_joints is None  # fresh server, no command yet
    servicer._kin = _JumpKin(kin, _flip(arm.get_positions()))
    resp = servicer.SendCartesianDelta(_Delta(), _Ctx())
    assert not resp.success
    assert "IK jump" in resp.error
    assert servicer._latest_target_joints is None  # nothing handed to the interpolator


def test_latch_resync_matches_fk(rig):
    """RA-13: on the latching violation the target is re-synced to
    FK(measured), but the rollback then still subtracted the rejected delta
    from that FRESH target, leaving it offset by the delta (10 mm here)."""
    servicer, arm, kin, _ = rig
    servicer._max_ik_jump_violations = 1
    servicer._latest_target_joints = arm.get_positions()  # a previous accepted command
    servicer._kin = _JumpKin(kin, _flip(arm.get_positions()))
    rotated = [0.0, 1.0, 0.0, -1.0, 0.0, 0.0]  # 90 deg about z, also rejected
    resp = servicer.SendCartesianDelta(_Delta(dx=0.01, dr6d=rotated), _Ctx())
    assert not resp.success
    assert not servicer._interp_enabled  # latched
    fk = kin.forward(arm.get_positions())
    assert np.allclose(servicer._target_pos, fk[:3, 3], atol=1e-6)
    assert np.allclose(rotation_6d_to_matrix(servicer._target_r6d), fk[:3, :3], atol=1e-6)


def test_a_failed_reset_keeps_the_gate_latch(gated):
    """A Reset that fails mid-ramp must not clear a collision gate latch: the arm stays frozen."""
    srv, now, block = gated
    block[0] = True
    for t in (0.0, 0.5, 1.0):
        _send_at(srv, now, t)
    assert not srv._interp_enabled
    block[0] = False
    srv._arm.fail_after = 3
    assert not srv.Reset(_ResetReq(), _Ctx()).success
    srv._arm.fail_after = None
    r = _send_at(srv, now, 2.0)
    assert not r.success and "frozen" in r.error and "collision gate" in r.error
    assert srv.Reset(_ResetReq(), _Ctx()).success and _send_at(srv, now, 3.0).success


# --------------------------------------------------------------------------- #
# Joint gate: what it is compared with, and what a failure leaves behind
# --------------------------------------------------------------------------- #

def _gated(rig, gate, **kw):
    """A servicer on the rig's arm with `gate` as its joint gate (the rig's own one stopped)."""
    rig[0].stop()
    _, arm, kin, home = rig
    srv = ArmServicer(arm, kin, home, start_time=0.0, interp_hz=200.0, interp_alpha=1.0, joint_gate=gate, **kw)
    srv.stop()                              # no interpolator: the test moves the fake arm itself
    return srv, arm


def test_the_gate_is_given_the_last_accepted_target_not_the_measured_pose(rig):
    """A gate that allows "retreats" must compare with where the arm was last TOLD to go: an arm
    sagging toward the obstacle makes every step into it look like a retreat from the measured pose."""
    seen = []

    def gate(q, held):
        seen.append((np.array(q), np.array(held)))

    srv, arm = _gated(rig, gate)
    start = arm.get_positions()
    assert srv.SendCartesianDelta(_Delta(dz=0.001), _Ctx()).success
    np.testing.assert_allclose(seen[0][1], start)          # no target yet: the measured pose
    arm.positions = arm.positions - 0.05                   # the arm sags away from its target
    assert srv.SendCartesianDelta(_Delta(dz=0.001), _Ctx()).success
    np.testing.assert_array_equal(seen[1][1], seen[0][0])  # the first accepted target, not the sag


@pytest.mark.parametrize("where", ["gate", "lead_guard"])
def test_an_exception_leaves_no_delta_in_the_integrator(rig, where):
    """The client is told the command failed, so the arm must never execute it later: an exception
    anywhere in the update (a bus read in the lead guard, the gate) rolls the target back."""
    broken = [True]

    def gate(q, held):
        if where == "gate" and broken[0]:
            raise RuntimeError("gate failed")

    srv, arm = _gated(rig, gate)
    pos, r6d = srv._target_pos.copy(), srv._target_r6d.copy()
    arm.read_fails = where == "lead_guard"
    turn = [0.999, 0.04, 0.0, -0.04, 0.999, 0.0]
    for _ in range(5):
        assert not srv.SendCartesianDelta(_Delta(dz=0.005, dr6d=turn), _Ctx()).success
    np.testing.assert_allclose(srv._target_pos, pos, atol=1e-12)
    np.testing.assert_allclose(srv._target_r6d, r6d, atol=1e-12)
    broken[0], arm.read_fails = False, False
    assert srv.SendCartesianDelta(_Delta(dz=0.001), _Ctx()).success
    assert np.linalg.norm(srv._target_pos - pos) < 0.002   # this command's 1 mm only


def test_a_pause_between_refusals_does_not_latch(gated):
    """The latch means "the client has been pushing for gate_latch_s": two refusals with silence
    between them (a teleoperator brushed the margin, then held still) are not that."""
    srv, now, block = gated
    block[0] = True
    for t in (0.0, 2.0, 4.0):
        r = _send_at(srv, now, t)
        assert r.error.startswith("blocked:") and srv._interp_enabled, t
    for t in (4.4, 4.8):                                     # pushing again, from 4.0 on
        assert _send_at(srv, now, t).error.startswith("blocked:")
    assert "frozen" in _send_at(srv, now, 5.0).error         # 1.0 s after the pause ended


def test_ff2_drops_its_feedforward_when_the_path_ahead_is_refused(rig):
    """ff2 runs ahead of the accepted target; where the gate would refuse what lies ahead, the
    command must settle AT the target. The refused region itself is not reached here: every
    command is accepted."""
    rig[0].stop()
    _, arm, kin, home = rig
    now, wall = [0.0], [None]
    srv = ArmServicer(arm, kin, home, start_time=0.0, interp_hz=50.0, interp_mode="ff2", clock=lambda: now[0],
                      joint_gate=lambda q, held: "wall" if wall[0] is not None and q[0] > wall[0] else None)
    srv.stop()
    srv._current_cmd_joints = home.copy()

    def drive(seconds):
        """A 0.5 rad/s ramp of joint 0 at 30 Hz through the servicer's own command slot."""
        for _ in range(round(seconds * 150)):
            now[0] += 1 / 150
            k = round(now[0] * 150)
            if k % 5 == 0:
                q = (home if srv._latest_target_joints is None else srv._latest_target_joints).copy()
                q[0] += 0.5 / 30
                srv._kin = _JumpKin(kin, q)                  # IK returns exactly this
                assert srv.SendCartesianDelta(_Delta(), _Ctx()).success
            if k % 3 == 0 and srv._latest_target_joints is not None:
                srv._current_cmd_joints = srv._interp_next(srv._latest_target_joints, now[0])

    drive(1.0)
    assert srv._ff_vel_est[0] == pytest.approx(0.5, rel=0.2)      # free space: fed forward
    wall[0] = srv._latest_target_joints[0] + 0.02 + 0.5 / 30 * 3  # 3 accepted commands from here
    drive(0.1)
    assert srv._ff_vel_est[0] == 0.0                              # near it: no feedforward
    assert srv._current_cmd_joints[0] <= srv._latest_target_joints[0] + 1e-3


# --------------------------------------------------------------------------- #
# Setpoint gate: every command SENT (interpolator steps, the Reset ramp)
# --------------------------------------------------------------------------- #

def _wall(limit):
    """A gate on joint 0: refuses beyond limit[0] (rad) unless the arm is backing out."""
    return lambda q, held: "wall" if q[0] > limit[0] and not q[0] < held[0] else None


@pytest.mark.parametrize("mode", ["exp", "ff2"])
def test_a_refused_setpoint_stops_the_arm_and_the_next_command_starts_there(rig, mode):
    """The target is clear for the joint gate, the way to it is not: the command stops short, at
    rest, and the next command moves from the stop, so backing out works at once."""
    rig[0].stop()
    _, arm, kin, home = rig
    now, limit = [0.0], [home[0] + 0.1]
    srv = ArmServicer(arm, kin, home, start_time=0.0, interp_hz=50.0, interp_mode=mode, clock=lambda: now[0],
                      setpoint_gate=_wall(limit))
    srv.stop()
    srv._current_cmd_joints = home.copy()
    srv._latest_target_joints = home + np.eye(len(home))[0] * 0.2

    def ticks(n):
        for _ in range(n):
            now[0] += 0.02
            srv._current_cmd_joints = srv._interp_next(srv._latest_target_joints, now[0])
            assert srv._current_cmd_joints[0] <= limit[0]

    ticks(50)
    stop = srv._current_cmd_joints.copy()
    assert stop[0] > home[0] + 0.02                              # it moved, then stopped at the wall
    seen = []
    real = kin.inverse

    class _Kin(_JumpKin):
        def inverse(self, tf, current_joint_positions=None):
            seen.append((tf.copy(), current_joint_positions.copy()))
            return real(tf, current_joint_positions=current_joint_positions)

    srv._kin = _Kin(kin, home)
    assert srv.SendCartesianDelta(_Delta(dz=0.002), _Ctx()).success
    np.testing.assert_allclose(seen[0][1], stop)                 # solved from the stop ...
    at_stop = kin.forward(stop)
    assert np.linalg.norm(seen[0][0][:3, 3] - at_stop[:3, 3]) == pytest.approx(0.002, abs=1e-6)     # ... 2 mm on
    srv._latest_target_joints = stop - np.eye(len(home))[0] * 0.1     # away from the wall
    ticks(60)
    assert srv._current_cmd_joints[0] == pytest.approx(stop[0] - 0.1, abs=2e-3)


def test_reset_refuses_a_path_through_the_wall(rig, fast_reset):
    """The goal is clear, the straight way to it is not: refused before anything moves. A running
    arm keeps running; a frozen one stays frozen."""
    rig[0].stop()
    _, arm, kin, home = rig
    start, goal = home.copy(), home.copy()
    goal[0] += 0.4

    def between(q, held):
        return "wall" if 0.15 < q[0] - home[0] < 0.25 else None

    srv = ArmServicer(arm, kin, home, start_time=0.0, interp_hz=200.0, interp_alpha=1.0, setpoint_gate=between)
    srv.stop()
    arm.commands.clear()
    for enabled in (True, False):
        srv._interp_enabled = enabled
        r = srv.Reset(_ResetReq(goal.tolist()), _Ctx())
        assert not r.success and "Reset refused" in r.error and "wall" in r.error and "torque" in r.error
        assert not arm.commands and srv._interp_enabled is enabled
    np.testing.assert_array_equal(arm.get_positions(), start)
    goal[0] = home[0] + 0.1                                      # short of the wall: runs
    assert srv.Reset(_ResetReq(goal.tolist()), _Ctx()).success and srv._interp_enabled


def test_torque_off_during_the_path_check_aborts_the_reset(rig, fast_reset):
    rig[0].stop()
    _, arm, kin, home = rig
    srv = ArmServicer(arm, kin, home, start_time=0.0, interp_hz=200.0, interp_alpha=1.0,
                      setpoint_gate=lambda q, held: setattr(srv, "_torque_off_seq", srv._torque_off_seq + 1))
    srv.stop()
    arm.commands.clear()
    r = srv.Reset(_ResetReq((home + 0.1).tolist()), _Ctx())
    assert not r.success and "torque" in r.error and not arm.commands and not srv._interp_enabled


def test_holding_inside_the_margin_is_not_pushing(gated):
    """Hold commands from a pose the gate refuses (hand-placed too close): accepted, no latch, and
    the target does not move. A real push from there is still refused and still latches."""
    srv, now, block = gated
    srv._latest_target_joints = srv._arm.get_positions()
    srv._sync_target_from_joints(srv._latest_target_joints)
    held, pos, block[0] = srv._latest_target_joints, srv._target_pos.copy(), True
    for t in np.arange(0.0, 3.0, 0.1):
        now[0] = t
        assert srv.SendCartesianDelta(_Delta(), _Ctx()).success and srv._interp_enabled
    assert srv._latest_target_joints is held
    np.testing.assert_array_equal(srv._target_pos, pos)
    for t in (3.0, 3.4, 3.8):
        assert _send_at(srv, now, t).error.startswith("blocked:")
    assert "frozen" in _send_at(srv, now, 4.1).error


def test_torque_off_replaces_the_latch_as_the_reason_of_the_freeze(gated):
    srv, now, block = gated
    block[0] = True
    for t in (0.0, 0.5, 1.0):
        _send_at(srv, now, t)
    assert "collision gate" in _send_at(srv, now, 1.1).error
    srv.SetTorque(type("R", (), {"enable": False})(), _Ctx())
    r = _send_at(srv, now, 1.2)
    assert "torque off" in r.error and "collision gate" not in r.error


# --------------------------------------------------------------------------- #
# Torque off: nothing may be waiting to move the arm when the torque comes back
# --------------------------------------------------------------------------- #

class LimpArm(FakeArm):
    """Motors that ignore commands while the torque is off (as the real ones)."""

    def send_command_rad(self, joint_angles_rad):
        with self._lock:
            on = self.torque
            self.commands.append((on, np.asarray(joint_angles_rad) - self.positions))
            if on:
                self.positions = np.asarray(joint_angles_rad, float).copy()

    def moved_by(self):
        """The largest step (rad) sent to powered motors."""
        with self._lock:
            return max((np.abs(d).max() for on, d in self.commands if on), default=0.0)


def _torque(srv, on):
    return srv.SetTorque(type("R", (), {"enable": on})(), _Ctx())


@pytest.mark.parametrize("starts_limp", [False, True])
def test_torque_on_never_kicks_the_arm(rig, fast_reset, starts_limp):
    """Torque off (or never on yet: the reBot server), the arm moved by hand, then Reset and moves
    BEFORE the torque-on. Reset used to report success and leave the interpolator streaming home, so
    the motors were enabled far from their command and the arm jumped. Both are refused."""
    rig[0].stop()
    _, _, kin, home = rig
    arm = LimpArm(len(home), start=home)
    arm.torque = not starts_limp
    srv = ArmServicer(arm, kin, home, start_time=0.0, interp_hz=200.0, interp_alpha=0.3, torque_on=not starts_limp)
    try:
        if not starts_limp:
            assert _torque(srv, False).success
        with arm._lock:
            arm.positions = home + 0.3                           # moved by hand
        r = srv.Reset(_ResetReq(), _Ctx())
        assert not r.success and "torque is off" in r.error
        r = srv.SendCartesianDelta(_Delta(dz=0.002), _Ctx())
        assert not r.success and "frozen" in r.error and "turn it on" in r.error
        _settle(0.05)
        assert not arm.commands
        assert _torque(srv, True).success
        _settle(0.1)
        assert arm.commands and arm.moved_by() < 1e-9            # holds where the hand left it
        np.testing.assert_allclose(arm.get_positions(), home + 0.3)
        assert srv.Reset(_ResetReq(), _Ctx()).success            # and Reset works again
        np.testing.assert_allclose(arm.get_positions(), home, atol=1e-6)
    finally:
        srv.stop()


def test_torque_on_after_a_motor_fault_holds_the_sagged_pose(rig):
    """The motors dropped out on their own (fault, power) and the arm sagged while the interpolator
    kept streaming: switching the torque on again must hold the sagged pose, not jump back."""
    rig[0].stop()
    _, _, kin, home = rig
    arm = LimpArm(len(home), start=home)
    enable = arm.set_torque

    def slow_enable(on):                                         # the real enable takes several CAN frames
        enable(on)
        time.sleep(0.05)

    arm.set_torque = slow_enable
    srv = ArmServicer(arm, kin, home, start_time=0.0, interp_hz=200.0, interp_alpha=0.3)
    try:
        assert _torque(srv, True).success                        # a target to hold: the stream starts
        with arm._lock:
            arm.torque = False                                   # not through SetTorque
            arm.positions = home - 0.2
            arm.commands.clear()
        _settle(0.05)
        assert arm.commands                                      # still streaming
        assert _torque(srv, True).success
        _settle(0.05)
        assert arm.moved_by() < 1e-9
        np.testing.assert_allclose(arm.get_positions(), home - 0.2)
    finally:
        srv.stop()


def test_no_command_is_sent_after_a_pause(rig):
    """A step under way when the interpolator is paused (here: waiting for the bus) must finish
    before the pause returns, or it would reach the motors after they were enabled."""
    servicer, arm, _, _ = rig
    _torque(servicer, True)                                      # a target: the stream runs
    entered, go, real = threading.Event(), threading.Event(), arm.send_command_rad

    def slow_bus(q):
        entered.set()
        go.wait(2.0)
        real(q)

    arm.send_command_rad = slow_bus
    assert entered.wait(1.0)
    p = threading.Thread(target=servicer._pause_interp)
    p.start()
    _settle(0.05)
    assert p.is_alive()                                          # waits for the step
    go.set()
    p.join()
    n = len(arm.commands)
    _settle(0.05)
    assert len(arm.commands) == n


def _reset_during_set_torque(servicer, arm, goal, on):
    """A Reset that arrives while SetTorque(on) is at work: it waits for the lock and runs next.
    Returns its reply, and the interpolator's state at each command the Reset itself sent."""
    out, seen, real_torque, real_send = {}, [], arm.set_torque, arm.send_command_rad
    t = threading.Thread(target=lambda: out.setdefault("r", servicer.Reset(_ResetReq(goal.tolist()), _Ctx())))

    def set_torque(enable):
        real_torque(enable)
        t.start()
        while not servicer._reset_busy.locked():
            time.sleep(0.001)

    def send(q):
        if threading.current_thread() is t:
            seen.append(servicer._interp_enabled)
        real_send(q)

    arm.set_torque, arm.send_command_rad = set_torque, send
    assert _torque(servicer, on).success
    t.join()
    return out["r"], seen


def test_a_reset_arriving_after_a_torque_off_is_refused(rig, fast_reset):
    """A Reset that waited behind the torque-off used to run after it and re-arm the interpolator."""
    servicer, arm, _, home = rig
    r, seen = _reset_during_set_torque(servicer, arm, home + 0.1, on=False)
    assert not r.success and "torque is off" in r.error and not seen
    assert not servicer._interp_enabled and servicer._torque_off


def test_a_reset_waiting_behind_torque_on_pauses_the_interpolator(rig, fast_reset):
    """SetTorque(True) re-arms the interpolator; a Reset that waited for it must still ramp alone."""
    servicer, arm, _, home = rig
    r, seen = _reset_during_set_torque(servicer, arm, home + 0.1, on=True)
    assert r.success and len(seen) >= 3 and not any(seen)


def test_only_one_reset_runs_at_a_time(rig, monkeypatch):
    """While a Reset runs, other Resets, moves and torque-ons are refused at once: queued, they filled
    the gRPC workers and a torque-off waited for them, and they ran after the Reset."""
    from gripette_core import arm_service
    monkeypatch.setattr(arm_service, "RESET_DURATION_S", 0.4)
    servicer, arm, _, home = rig
    out = {}
    first = threading.Thread(target=lambda: out.setdefault("r", servicer.Reset(_ResetReq((home + 0.2).tolist()), _Ctx())))
    first.start()
    _settle(0.1)
    r = servicer.Reset(_ResetReq((home - 0.2).tolist()), _Ctx())
    assert not r.success and "another Reset" in r.error
    for r in (servicer.SendCartesianDelta(_Delta(dz=0.002), _Ctx()), _torque(servicer, True)):
        assert not r.success and "a Reset is running" in r.error
    assert first.is_alive()                                      # none of them waited for it
    first.join()
    assert out["r"].success and servicer._interp_enabled
    np.testing.assert_allclose(arm.get_positions(), home + 0.2, atol=1e-6)
    assert servicer.Reset(_ResetReq(), _Ctx()).success           # free again


# --------------------------------------------------------------------------- #
# The arm's own limits behind the setpoint gate; freezes; Reset from inside the margin
# --------------------------------------------------------------------------- #

class LimitedArm(FakeVelArm):
    """A driver that keeps each joint of a command within 8 deg of the measured pose (the OpenArm's)."""

    clamp_gate = None
    fail_next = 0                                                # bus writes to lose

    def send_command_rad(self, q, vel=None):
        if self.fail_next:
            self.fail_next -= 1
            raise OSError("simulated bus write failure")
        meas = self.get_positions()
        lim = meas + np.clip(q - meas, -np.radians(8), np.radians(8))
        if self.clamp_gate is not None and np.abs(lim - q).max() > 1e-9:
            reason = self.clamp_gate(lim, meas)
            if reason:
                from gripette_core.arm_service import CommandRefused
                raise CommandRefused(reason, meas)
        super().send_command_rad(lim, vel)


def _limited(rig, wall):
    """A blocked arm asked to go 0.6 rad on joint 0 and 0.2 on joint 1. The straight way is clear
    for `wall`; the same way with joint 0 held back by the limit is not."""
    rig[0].stop()
    _, _, kin, home = rig
    now, arm = [0.0], LimitedArm(len(home), start=home)
    srv = ArmServicer(arm, kin, home, start_time=0.0, interp_hz=50.0, interp_mode="ff2", motor_vel_ff=True,
                      clock=lambda: now[0], setpoint_gate=wall)
    srv.stop()
    return srv, arm, now, home


def _corner(home):
    """Refuses joint 1 ahead of joint 0 by more than the straight line allows."""
    def wall(q, held):
        d = q - home
        return "corner" if d[1] > 0.06 and d[0] < 2.0 * d[1] else None
    return wall


def test_a_command_limited_by_the_driver_is_checked_again(rig):
    """The gate approved the command, the driver then held joint 0 back: the motors must not get
    that other pose. The arm stops pressing and holds where it is."""
    home = rig[3]
    srv, arm, now, home = _limited(rig, _corner(home))
    arm.stalled = True
    srv._current_cmd_joints = home.copy()
    far = home.copy()
    far[:2] += (0.6, 0.2)
    srv._latest_target_joints = far
    for _ in range(100):
        now[0] += 0.02
        srv._tick()
    wall = _corner(home)
    assert len(arm.commands) >= 100 and not any(wall(q, None) for q in arm.commands)
    assert srv._setpoint_stops == 1
    np.testing.assert_array_equal(arm.commands[-1], home)        # released, and stays so
    assert not arm.velocities[-1].any()
    arm.stalled = False                                          # free again: the next command moves on from here
    assert srv.SendCartesianDelta(_Delta(dz=0.002), _Ctx()).success
    assert np.abs(srv._latest_target_joints - home).max() < 0.1


def test_a_reset_held_on_the_way_lets_go(rig, fast_reset):
    home = rig[3]
    srv, arm, _, home = _limited(rig, _corner(home))
    arm.stalled = True
    far = home.copy()
    far[:2] += (0.6, 0.2)
    r = srv.Reset(_ResetReq(far.tolist()), _Ctx())
    assert not r.success and "does not follow" in r.error and not srv._interp_enabled
    wall = _corner(home)
    assert not any(wall(q, None) for q in arm.commands)
    np.testing.assert_array_equal(arm.commands[-1], home)
    r = srv.SendCartesianDelta(_Delta(), _Ctx())
    assert "frozen (Reset failed" in r.error


@pytest.mark.parametrize("freeze", ["ik_jump", "gate_latch", "reset_refused"])
def test_a_freeze_in_motion_ends_at_zero_speed(rig, freeze):
    """The motors keep the last command they got: left with its velocity reference, they push the arm
    past it (1.3 deg at 1.1 rad/s on the OpenArm elbow) until the Reset."""
    rig[0].stop()
    _, _, kin, home = rig
    now, shut = [0.0], [False]
    arm = FakeVelArm(len(home), start=home)
    srv = ArmServicer(arm, kin, home, start_time=0.0, interp_hz=50.0, interp_mode="exp", motor_vel_ff=True,
                      clock=lambda: now[0], gate_latch_s=0.5, joint_gate=lambda q, held: "shut" if shut[0] else None,
                      setpoint_gate=lambda q, held: "shut" if shut[0] else None)
    srv.stop()
    srv._current_cmd_joints = home.copy()
    srv._latest_target_joints = home + 0.2
    srv._tick()
    last = arm.commands[-1]
    assert arm.velocities[-1].any()                              # moving
    if freeze == "ik_jump":
        srv._kin = _JumpKin(kin, home + 2.0)
        for _ in range(2):
            srv.SendCartesianDelta(_Delta(), _Ctx())
    else:
        shut[0] = True
        if freeze == "gate_latch":
            for now[0] in (0.0, 0.4, 0.8):
                srv.SendCartesianDelta(_Delta(dz=0.005), _Ctx())
        else:
            assert "Reset refused" in srv.Reset(_ResetReq((home + 0.3).tolist()), _Ctx()).error
    assert srv._interp_enabled is (freeze == "reset_refused")
    np.testing.assert_array_equal(arm.commands[-1], last)
    assert len(arm.commands) == 2 and (arm.velocities[-1] is None or not arm.velocities[-1].any())


def test_a_reset_leaving_the_margin_may_not_come_back_in(rig, fast_reset):
    """Starting 2 mm inside, the path clears the margin and comes back to 4 mm: closer than the
    margin, though farther than the start."""
    rig[0].stop()
    _, arm, kin, home = rig
    dip = [True]

    def gap(q):
        x = q[0] - home[0]                                       # 0 .. 0.4 rad along the path
        g = 2.0 + 60.0 * x
        return g if x < 0.2 or not dip[0] else max(4.0, g - 200.0 * (x - 0.2))

    srv = ArmServicer(arm, kin, home, start_time=0.0, interp_hz=200.0,
                      setpoint_gate=lambda q, held: "close" if gap(q) < 8.0 and not gap(q) > gap(held) else None)
    srv.stop()
    goal = home.copy()
    goal[0] += 0.4
    arm.commands.clear()
    r = srv.Reset(_ResetReq(goal.tolist()), _Ctx())
    assert not r.success and "Reset refused" in r.error and not arm.commands
    dip[0] = False                                               # same start, the way stays clear: allowed
    assert srv.Reset(_ResetReq(goal.tolist()), _Ctx()).success


def _moving(rig):
    """A LimitedArm under way: its last command carries a velocity."""
    srv, arm, now, home = _limited(rig, lambda q, held: None)
    srv._current_cmd_joints = home.copy()
    srv._latest_target_joints = home + 0.1
    srv._tick()
    assert arm.velocities[-1].any()
    return srv, arm, home


def test_the_rest_command_of_a_freeze_survives_a_lost_write(rig):
    srv, arm, _ = _moving(rig)
    arm.fail_next = 1
    srv._pause_interp(hold=True)
    assert not srv._interp_enabled and arm.velocities[-1] is None


def test_a_failed_torque_on_leaves_the_motors_at_rest(rig):
    srv, arm, _ = _moving(rig)

    def set_torque(enable):
        raise OSError("simulated enable failure")

    arm.set_torque = set_torque
    r = _torque(srv, True)
    assert not r.success and "enable failure" in r.error and not srv._interp_enabled
    assert arm.velocities[-1] is None
    np.testing.assert_allclose(arm.commands[-1], arm.get_positions())


def test_the_stop_is_announced_once_the_target_is_replaced(rig):
    """A Cartesian command that saw the stop before the new target restarted from the old one."""
    home = rig[3]
    srv, arm, now, home = _limited(rig, _corner(home))
    arm.stalled = True
    srv._current_cmd_joints = home.copy()
    srv._latest_target_joints = home.copy()
    srv._latest_target_joints[:2] += (0.6, 0.2)
    seen, real = [], srv._note_setpoint_stop
    srv._note_setpoint_stop = lambda why: (seen.append(srv._latest_target_joints.copy()), real(why))
    for _ in range(100):
        now[0] += 0.02
        srv._tick()
    assert len(seen) == 1
    np.testing.assert_array_equal(seen[0], home)


def test_a_reset_that_cannot_read_the_arm_is_named(rig, fast_reset):
    srv, arm, _, home = _limited(rig, lambda q, held: None)
    arm.read_fails = True
    assert not srv.Reset(_ResetReq(), _Ctx()).success
    arm.read_fails = False
    assert "frozen (Reset failed: no feedback" in srv.SendCartesianDelta(_Delta(), _Ctx()).error


def test_the_gate_sees_commands_as_the_driver_clips_them(rig, fast_reset):
    """A Reset beyond a joint limit: the arm stops at the limit, which is where the wall is. The
    unclipped path ends clear of it."""
    home = rig[3]
    srv, arm, _, home = _limited(rig, lambda q, held: "wall" if 0.15 < q[0] - home[0] < 0.25 else None)
    top = home.copy() + 10.0
    top[0] = home[0] + 0.2
    arm.clip_to_limits = lambda q: np.minimum(q, top)
    assert srv._setpoint_refusal(home + 0.4, home) == "wall"
    arm.clip_to_limits = lambda q: np.minimum(q, home + 0.1)     # a limit short of the wall: clear
    assert srv.Reset(_ResetReq((home + 0.4).tolist()), _Ctx()).success


def test_a_command_from_before_the_torque_off_is_never_sent_again(rig, fast_reset):
    """Torque off in motion, the arm moved by hand, torque on, Reset before the next interpolator
    step: the Reset's rest command was the one from before the torque-off, a jump."""
    srv, arm, home = _moving(rig)
    assert _torque(srv, False).success
    arm.positions = home - 0.5
    arm.commands.clear()
    assert _torque(srv, True).success
    assert srv.Reset(_ResetReq(), _Ctx()).success
    assert np.abs(arm.commands[0] - (home - 0.5)).max() < 0.1    # the ramp's first step


def test_torque_on_is_refused_with_a_joint_far_past_its_limit(rig):
    """The driver would pull the joint back to its limit while SetTorque answers "holding"."""
    srv, arm, _, home = _limited(rig, lambda q, held: None)
    arm.clip_to_limits = lambda q: np.minimum(q, home + 0.3)
    assert _torque(srv, False).success
    arm.positions = home.copy()
    arm.positions[1] += 0.3 + np.radians(6)
    r = _torque(srv, True)
    assert not r.success and srv._kin.joint_names[1] in r.error and "past its limit" in r.error
    assert arm.torque is False and srv._torque_off and not srv._interp_enabled
    arm.positions[1] -= np.radians(2)                            # 4 deg past: resting on its stop
    assert _torque(srv, True).success


def test_a_torque_on_that_cannot_read_the_arm_leaves_it_at_rest(rig):
    srv, arm, _ = _moving(rig)
    last = arm.commands[-1]

    def set_torque(enable):
        arm.read_fails = True

    real, arm.set_torque = arm.send_command_rad, set_torque

    def send(q, vel=None):                                       # writes still work
        arm.read_fails = False
        real(q, vel)

    arm.send_command_rad = send
    assert not _torque(srv, True).success
    assert arm.velocities[-1] is None
    np.testing.assert_allclose(arm.commands[-1], last)


def test_the_arm_asks_about_the_pose_it_would_send(rig):
    """The clamp gate judges the pose as it is: clipping it to the joint limits first would judge another."""
    srv, arm, _, home = _limited(rig, lambda q, held: "wall" if q[0] > home[0] + 0.5 else None)
    arm.clip_to_limits = lambda q: np.minimum(q, home + 0.3)
    assert srv._setpoint_refusal(home + 0.6, home) is None       # ends at the limit
    assert arm.clamp_gate(home + 0.6, home) == "wall"
