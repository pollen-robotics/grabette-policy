"""The arm-side gRPC service, shared by every Gripette-equipped arm.

This is the behaviour a policy actually talks to: the Cartesian integrator,
the joint-space setpoint interpolator, the IK-jump watchdog, the target-lead
(contact) guard and the reset ramp. It was written and tuned against the
OpenArm on real hardware; none of it is OpenArm-specific, and all of it is
exactly what a second arm must reproduce bit-for-bit if one trained policy is
to drive either. Hence one copy, here, rather than one per robot.

An arm supplies two things:

  * an `ArmInterface` — three methods over whatever bus it has, and
  * a `Kinematics` bound to its `ArmSpec` (which carries the joint names and
    therefore the joint COUNT: 7 on the OpenArm, 6 on the reBot).

plus its own home pose, and optionally a `joint_gate` - a callable that can
veto an IK solution before it is commanded, which is how an arm declares the
obstacles it must not drive into. Everything else is common.

Deliberately free of placo and mujoco at import time: `Kinematics` is only
referenced as a type annotation, so a client can import the servicer without
the solver stack present.
"""

from __future__ import annotations

import contextlib
import logging
import threading
import time
from typing import TYPE_CHECKING, Protocol

import numpy as np

from gripette_core.proto import arm_pb2, arm_pb2_grpc
from gripette_core.rotation import (delta_6d_to_matrix, rotation_6d_to_matrix,
                                    rotation_matrix_to_6d)

if TYPE_CHECKING:
    from gripette_core.kinematics import Kinematics

logger = logging.getLogger(__name__)

# Reset interpolation: move from current to home over this many seconds.
RESET_DURATION_S = 3.0
RESET_HZ = 50

# Joint setpoint interpolator modes (ArmServicer interp_mode).
#  * "exp" (default): next = cur + alpha * (target - cur). Smooth, but a
#    first-order lag: on a target moving at constant speed the command trails it
#    by v * (1 - alpha) / (alpha * interp_hz), ~0.13 s at alpha 0.3 / 50 Hz.
#  * "ff2": a critically damped 2nd-order tracker of the target with a velocity
#    FEEDFORWARD estimated from successive IK targets (their arrival times), the
#    target extrapolated with that velocity between commands. Zero steady-state
#    lag on a constant-velocity target; continuous command velocity (smooth).
#    The feedforward is guarded so the command never runs ahead of the last
#    ACCEPTED target by more than FF2_MAX_LEAD_RAD (review Task 34 C1/I1/I2):
#      - per-command velocities use an arrival interval floored at
#        FF2_MIN_DT_FRAC x the command period, so a catch-up burst of
#        back-to-back commands is not a velocity spike;
#      - the estimate is the MEDIAN of the last FF2_VEL_MEDIAN per-command
#        velocities (a single jump, e.g. an ACT chunk seam, is not fed forward),
#        clamped to FF2_MAX_VEL_RAD_S;
#      - a hold, a pause (> FF2_MAX_GAP_S), a rejected command (any guard) or no
#        new command within FF2_EXTRAP_PERIODS x the command period zeroes it:
#        the setpoint settles AT the last accepted target.
#    The command period is MEASURED (running median of the arrival intervals,
#    review N1): the client may send at 10, 30 or 50 Hz (evaluate.py --fps).
INTERP_MODES = ("exp", "ff2")
FF2_WN = 15.0             # rad/s natural frequency (critically damped): step jerk ~ the exp filter's
FF2_MIN_HZ = 25.0         # ff2 refuses slower interpolators (semi-implicit Euler: wn/hz must stay < ~0.6)
FF2_DEFAULT_PERIOD_S = 1.0 / 30.0   # command period assumed until FF2_PERIOD_SETTLE intervals are seen
FF2_PERIOD_WINDOW = 9     # running median over this many arrival intervals (bursts are outliers)
FF2_PERIOD_SETTLE = 5     # intervals before the measured period is used (and logged once)
FF2_PERIOD_BOUNDS_S = (0.01, 0.15)   # the measured period is clamped to these (100 Hz .. ~6.7 Hz)
FF2_WARN_PERIOD_S = 1.0 / 15.0       # warn (once) when the client sends slower than 15 Hz
FF2_MIN_DT_FRAC = 0.9     # floor of the arrival interval in a per-command velocity, x the period
FF2_EXTRAP_PERIODS = 1.5  # no newer command within this x the period -> no feedforward, settle at the target
FF2_VEL_MEDIAN = 3        # the velocity estimate is the median of this many per-command velocities
FF2_MAX_VEL_RAD_S = 1.5   # per-joint cap of the feedforward velocity
FF2_REF_LEAD_RAD = 0.03   # the extrapolated reference leads the target by at most this (smooth bound)
FF2_MAX_LEAD_RAD = 0.04   # hard bound: the command never leads the last accepted target by more (in its
                          # direction of motion); a safety net above FF2_REF_LEAD_RAD: it fires only at
                          # joint speeds above ~0.8 rad/s (30 Hz commands; review N2)
FF2_MAX_GAP_S = 0.2       # targets further apart than this carry no velocity (a pause, not a motion)
FF2_HOLD_EPS_RAD = 2e-4   # a new target within this of the previous one (every joint) is a HOLD: the
                          # velocity estimate drops to 0 at once (IK re-solves a held pose with float noise)
FF2_GATE_LOOKAHEAD_S = 0.1   # with a joint gate: no feedforward when the target moved on at the current
                             # speed for this long would be refused (the command runs ahead of the
                             # target and needs ~1 / (e * FF2_WN) s of its speed to stop)

# Joint-gate latch: a silence longer than this between two refusals restarts the gate_latch_s timer (the
# client was not pushing). Longer than a policy's inference pause between chunks.
GATE_LATCH_MAX_GAP_S = 0.5

# Contact guard cap (mm), shared by every arm. 80 is the only value tuned on
# hardware (OpenArm, see its README "The contact guard"): above normal
# full-speed tracking lag; 40 gave false contact while lifting. The servers'
# --max_target_lead_mm defaults point here so the arms cannot drift apart.
DEFAULT_MAX_TARGET_LEAD_MM = 80.0


# Torque-on is refused when a joint was left further than this past its driver limit: the driver would pull
# it back to the limit at once, where the arm was asked to hold still. Below it: a joint resting on its
# stop, the encoder offset.
MAX_PAST_LIMIT_DEG = 5.0


class CommandRefused(Exception):
    """Raised by ArmInterface.send_command_rad, with nothing sent: the arm held the command back
    (too far from the measured pose) and its `clamp_gate` refused the result. measured: the joint positions (rad)
    the arm compared with."""

    def __init__(self, reason: str, measured: np.ndarray):
        super().__init__(reason)
        self.measured = np.asarray(measured, dtype=np.float64)


class ArmInterface(Protocol):
    """What the servicer needs from a physical (or simulated) arm.

    Three methods, all in RADIANS and in the order given by the arm's
    `ArmSpec.joint_names`. Unit conversion, joint-name mapping, caching and
    bus retries are the implementation's business, not the servicer's.
    """

    def get_positions(self) -> np.ndarray:
        """Current joint positions (rad), in ArmSpec order."""
        ...

    def send_command_rad(self, joint_angles_rad: np.ndarray) -> None:
        """Command joint positions (rad), in ArmSpec order.

        An arm that supports a motor velocity reference also accepts a second
        argument, the joint velocities (rad/s); the servicer passes it only when
        built with motor_vel_ff=True, so other arms need not accept it.

        For the setpoint gate, an arm whose driver changes a command before sending it has:
        - clip_to_limits(q) -> q, its joint limits: the servicer gates the clipped command, and refuses
          a torque-on with a joint more than MAX_PAST_LIMIT_DEG past them;
        - clamp_gate, None until the servicer sets it to its setpoint gate, (the command sent
          instead, the measured joints) -> reason | None: asked when the driver holds a command back
          because it is too far from the measured pose. On a reason, raise CommandRefused.
        A command AT the measured pose is then never held back: the arm can always be told to hold."""
        ...

    def set_torque(self, enable: bool) -> None:
        """Enable or disable torque on every arm motor.

        Disabling means the motors freewheel and the arm FALLS under gravity.
        Implementations are expected to make this robust against a single lost
        frame — a motor that silently keeps torque after a shutdown is a real
        hazard, observed on the OpenArm.
        """
        ...


class ArmServicer(arm_pb2_grpc.ArmServiceServicer):
    """Implements the same delta-target accumulation pattern as the simulator.

    SendCartesianDelta maintains an internal (_target_pos, _target_r6d). Deltas
    accumulate on that target (not on the current FK pose), avoiding drift from
    mechanical tracking errors. After IK, the target is re-synced to the FK of
    the commanded joints so it stays within a reachable neighborhood.

    Joint-space setpoint interpolation: SendCartesianDelta only computes IK and
    writes the target into a slot. A background thread at interp_hz drives the
    motors toward that slot (interp_mode: an exponential approach, or ff2's
    lag-free 2nd-order filter), filling in the time between sparse policy
    commands with a smooth joint trajectory. This is the standard fix for
    "smooth Cartesian in -> jerky motors out" with stiff MIT gains.
    """

    def __init__(
        self,
        arm: ArmInterface,
        kin: "Kinematics",
        home_joints: np.ndarray,
        start_time: float,
        interp_hz: float = 50.0,
        interp_alpha: float = 0.3,
        max_ik_jump_deg: float = 15.0,
        max_ik_jump_violations: int = 2,
        max_target_lead_mm: float = DEFAULT_MAX_TARGET_LEAD_MM,
        joint_gate=None,
        object_tracker=None,
        interp_mode: str = "exp",
        clock=time.monotonic,
        motor_vel_ff: bool = False,
        gate_latch_s: float = 0.0,
        setpoint_gate=None,
        torque_on: bool = True,
    ):
        """interp_mode: the joint setpoint interpolator, INTERP_MODES ("exp" = the
        alpha filter, unchanged default; "ff2" = zero-lag 2nd-order with velocity
        feedforward). clock: the time source that stamps each new IK target (ff2's
        velocity estimate and extrapolation); a simulator passes its sim time.
        motor_vel_ff: also send the command's joint velocity to the arm
        (send_command_rad(q, vel)): with MIT-style motors the damping term then
        tracks that velocity instead of braking every motion toward zero speed.
        Off by default; the arm must accept the second argument.
        gate_latch_s: when the joint gate has refused every command for at least this long
        (seconds of `clock`, from the first refusal; any accepted command, or
        GATE_LATCH_MAX_GAP_S without a refusal, restarts it), latch
        as the IK-jump watchdog does: motion frozen until Reset, the replies say "motion frozen
        (collision gate ...)". <= 0 (default): refusals never latch.
        setpoint_gate: same form as joint_gate, but asked about every joint command about to be
        SENT: each interpolator step and the whole Reset ramp before it starts (held = the
        previous command), and any command the arm's driver limits (see ArmInterface). joint_gate only sees the accepted targets; between two
        of them joints that lag differently pass through poses no target had. Give it a slightly
        smaller margin than joint_gate, so an arm following targets held AT the margin is not
        stopped. None (default): commands are sent unchecked.
        torque_on: False for an arm whose motors are still disabled when the server starts (the
        reBot): nothing moves and Reset is refused until SetTorque(enable=True)."""
        if interp_mode not in INTERP_MODES:
            raise ValueError(f"interp_mode must be one of {INTERP_MODES}, got {interp_mode!r}")
        if interp_mode == "ff2" and interp_hz < FF2_MIN_HZ:
            # semi-implicit Euler at wn = FF2_WN goes unstable near 18 Hz (review I3)
            raise ValueError(f"interp_mode 'ff2' needs interp_hz >= {FF2_MIN_HZ:.0f}, got {interp_hz}")
        self._interp_mode = interp_mode
        self._clock = clock
        self._motor_vel_ff = bool(motor_vel_ff)
        # (target array, its arrival stamp), published as ONE tuple by
        # SendCartesianDelta so a tick never pairs a target with another one's
        # stamp (review M2). A target written without it (a seed: start, Reset,
        # torque on, relax-on-contact, a sim reset) has no stamp: ff2 holds it.
        self._latest_target_stamped = None
        # ff2 state: command velocity, the feedforward velocity estimate, the
        # recent per-command velocities (median), the last target seen and its
        # stamp, the last tick time, a halt request (a rejected command), and the
        # command array ff2 last wrote (anything else in _current_cmd_joints means
        # it was re-seeded by one of the writers above).
        self._ff_cmd_vel = None
        self._ff_vel_est = None
        self._ff_raws = []
        self._ff_prev_target = None
        self._ff_prev_time = None
        self._ff_last_tick = None
        self._ff_halt = False
        self._ff_written = None
        # measured command period: recent arrival intervals (kept across resets)
        self._ff_intervals = []
        self._ff_period_logged = False
        self._arm = arm
        self._kin = kin
        # Optional eyes on the object being picked, for a SIMULATOR. A real arm
        # cannot see one, so None (the default) keeps the honest answers below:
        # Reset reports no cube, GetSuccessStatus reports no success. Supplied,
        # it must offer reset() -> (x, y, z) and status() -> (reached, lift_m).
        # Core never imports mujoco, so the geometry arrives as an object,
        # exactly as the bench gate arrives as `joint_gate`. The task's
        # definition of success lives in the tracker, not here: this service
        # drives an arm and has no business knowing what the arm is for.
        self._object_tracker = object_tracker
        # Optional veto on an IK solution: f(joint_angles_rad, held) -> reason | None,
        # held = the last accepted target (measured pose before the first one).
        # A reason string rejects the command; None accepts it. See the call
        # site in SendCartesianDelta for why it is a callable and not geometry.
        self._joint_gate = joint_gate
        # Gate latch: clock time of the first refusal of the current unbroken run of gate
        # refusals (None = the last command was not refused by the gate, or was accepted).
        self._gate_latch_s = float(gate_latch_s)
        self._gate_blocked_since = None
        self._gate_last_refusal = None          # clock time of the latest refusal of that run
        # Setpoint gate: called by the interp thread AND by Reset, hence its own lock (a MuJoCo
        # gate works in one shared MjData). `_setpoint_blocked` = the reason of the last stop, until
        # the next Cartesian command takes the stopped command as its starting point.
        self._setpoint_gate = setpoint_gate
        self._setpoint_gate_lock = threading.Lock()
        self._setpoint_blocked = None
        self._setpoint_stops = 0
        if setpoint_gate is not None and hasattr(arm, "clamp_gate"):
            arm.clamp_gate = self._gate_refusal
        self._moving_cmd = None                 # the last command sent, if it carried a velocity
        # Why motion is frozen, when it is not the default (IK-jump latch / torque off): the
        # frozen reply names it, so a client can tell a gate latch from an IK-jump latch.
        self._frozen_cause = None
        self._home_joints = np.asarray(home_joints, dtype=np.float64)
        self._start_time = start_time
        if len(self._home_joints) != len(kin.joint_names):
            raise ValueError(
                f"home_joints has {len(self._home_joints)} entries but the arm "
                f"has {len(kin.joint_names)} joints")
        self._cmd_lock = threading.Lock()

        # Setpoint interpolator state.
        # `_latest_target_joints` is an atomic slot (reference assignment is
        # atomic under the GIL); `_current_cmd_joints` is only touched by the
        # interp thread, so it needs no lock.
        self._interp_hz = interp_hz
        self._interp_alpha = interp_alpha
        self._latest_target_joints: np.ndarray | None = None
        # NOTE: any writer of _current_cmd_joints other than the interp tick
        # (Reset, SetTorque, relax-on-contact, a simulator) RE-SEEDS ff2: it
        # detects that the array is not the one it last wrote (by identity), so
        # always assign a new array there, never modify one in place.
        self._current_cmd_joints: np.ndarray | None = None
        # Torque as last requested through SetTorque. While it is off the interpolator must stay
        # paused: motors re-enabled under a streaming interpolator jump toward its target.
        self._torque_off = not torque_on
        self._interp_enabled = bool(torque_on)
        self._interp_running = True
        # Held by the interpolator during each step: see _pause_interp.
        self._tick_lock = threading.Lock()
        # Held by the running Reset. Meanwhile every other command but a torque-off is refused, not
        # queued: waiting calls would fill the gRPC workers and keep a torque-off from being
        # received at all (and a queued move would run after the Reset).
        self._reset_busy = threading.Lock()
        # Bumped by SetTorque(enable=False) BEFORE it waits for _cmd_lock. A
        # Reset ramp (which holds _cmd_lock for RESET_DURATION_S) polls it
        # every step and aborts, so the torque-off e-stop is never queued
        # behind a multi-second ramp.
        self._torque_off_seq = 0

        # IK-jump watchdog state. The threshold is per-joint per-step. A
        # singularity-driven branch flip on a 50 Hz policy loop usually shows
        # up as 30°+ on a single joint in one step, so 15° is a comfortable
        # margin between "normal motion" and "abrupt flip" at typical speeds.
        # Set <= 0 to disable.
        self._max_ik_jump_rad = float(np.deg2rad(max_ik_jump_deg))
        self._max_ik_jump_violations = int(max_ik_jump_violations)
        self._ik_jump_violations = 0

        # Target-runaway ("rubber band") guard. The integrator accumulates
        # deltas OPEN-LOOP on the target — right for tracking accuracy, but
        # under CONTACT (arm pressing the table/object, motors stalled by the
        # per-write safety clamp) the target keeps marching while the arm
        # doesn't, so (a) press torque grows unbounded and (b) a later retreat
        # command must first unwind the accumulated excess before the arm
        # physically moves — corrections look ignored. Cap how far the target
        # position may LEAD the measured FK pose. <= 0 disables.
        self._max_target_lead_m = float(max_target_lead_mm) / 1000.0
        self._lead_clamps = 0
        # Degenerate 6D deltas replaced by "no rotation" (see delta_6d_to_matrix).
        self._degenerate_r6d_count = 0
        # Windowed trip history (1=trip, 0=clean) — a dithering policy
        # interleaves lead-increasing and lead-reducing commands, so a
        # CONSECUTIVE counter never fires while the arm stays pressed at cap
        # depth. Relax triggers on >=3 trips within the last 8 commands.
        self._lead_trip_window = []

        self._sync_target_from_robot()

        self._interp_thread = threading.Thread(target=self._interp_loop, name="ArmInterpLoop", daemon=True)
        self._interp_thread.start()
        if self._interp_mode == "exp":
            logger.info(
                f"Joint interpolator ON: {self._interp_hz:.0f} Hz, alpha={self._interp_alpha:.2f} "
                f"(e-folding time ~{1000.0 / (self._interp_alpha * self._interp_hz):.0f} ms)"
            )
        else:
            logger.info(f"Joint interpolator ON: {self._interp_hz:.0f} Hz, mode ff2 (critically damped, "
                        f"wn {FF2_WN:.0f} rad/s, velocity feedforward, zero lag on a ramp)")

    def stop(self):
        self._interp_running = False
        if self._interp_thread.is_alive():
            self._interp_thread.join(timeout=2.0)

    def _sync_target_from_robot(self):
        """Reset internal target from the current robot FK pose."""
        self._sync_target_from_joints(self._arm.get_positions())

    def _sync_target_from_joints(self, joints: np.ndarray):
        """Set the internal Cartesian target to the FK of `joints`."""
        tf = self._kin.forward(joints)
        self._target_pos = tf[:3, 3].copy()
        self._target_r6d = rotation_matrix_to_6d(tf[:3, :3]).copy()

    def _tick(self):
        """One interpolator step: the next command toward the latest target, sent
        to the arm (with its joint velocity when motor_vel_ff)."""
        target = self._latest_target_joints  # atomic read (ref assignment)
        if target is None:
            return
        # ONE read per tick: SetTorque(False) may set the slot to None at any
        # moment, and re-reading it would then do None + ... and skip the tick.
        cur = self._current_cmd_joints
        if cur is None:
            # Seeding from the measured pose can RAISE: a driver may refuse to
            # report a pose when a motor sent no feedback, rather than
            # substituting 0.0 (which on the reBot is a hard stop for two
            # joints). The caller catches it: nothing joins the interp thread,
            # so an escaping exception would stop the arm being driven with no
            # error surfacing anywhere.
            cur = self._arm.get_positions()
        nxt = self._interp_next(target, self._clock(), cur)
        self._current_cmd_joints = nxt
        if not self._motor_vel_ff:
            vel = None
        elif self._interp_mode == "ff2":
            vel = self._ff_cmd_vel.copy()        # the filter's own command velocity
        else:
            vel = (nxt - cur) * self._interp_hz
        try:
            self._send(nxt, vel)
        except CommandRefused as e:
            # The arm is far behind its command (blocked, held by hand) and what the driver would
            # send instead is too close: stop pressing and hold where the arm IS. The next Cartesian
            # command restarts from there, as after any setpoint gate stop.
            self._current_cmd_joints = e.measured.copy()
            self._latest_target_joints = e.measured.copy()
            # after them: a Cartesian command arriving in between would clear it and restart from the old ones
            self._note_setpoint_stop(f"{e}, after the driver's limits (the arm is not following)")
            self._send(e.measured)

    def _send(self, q: np.ndarray, vel: np.ndarray | None = None):
        """Send one joint command; without a velocity the motors are told to be at rest there."""
        if vel is None:
            self._arm.send_command_rad(q)
            self._moving_cmd = None
        else:
            self._moving_cmd = q if np.any(vel) else None
            self._arm.send_command_rad(q, vel)

    def _rest_at(self, q: np.ndarray):
        """Tell the motors to be at rest at q. Tried again when a write fails: no other command follows."""
        for _ in range(3):
            try:
                self._send(q)
                return
            except CommandRefused as e:
                q = e.measured
            except Exception as e:
                logger.warning(f"Rest command not sent: {e}")
                time.sleep(0.005)
        logger.error("The motors may still hold a velocity reference: no rest command got through.")

    def _pause_interp(self, hold: bool = False):
        """Switch the interpolator off; when this returns, no step is under way any more, so
        nothing can be sent after it. hold: the motors stay on with no new command coming, so the
        last one is sent again at rest: its velocity reference would keep pushing the arm past it."""
        self._interp_enabled = False
        with self._tick_lock:
            if hold and self._moving_cmd is not None:
                self._rest_at(self._moving_cmd)
            elif not hold:
                # the torque is being switched: never to be sent again, the arm may be moved by hand
                self._moving_cmd = None

    def _interp_loop(self):
        """Drive motors at interp_hz toward the latest target (_interp_next: the
        exponential approach, or ff2)."""
        period = 1.0 / self._interp_hz
        while self._interp_running:
            tick = time.monotonic()
            with self._tick_lock:
                if self._interp_enabled:
                    try:
                        self._tick()
                    except Exception as e:
                        logger.warning(f"Interp tick skipped: {e}")
            elapsed = time.monotonic() - tick
            sleep_for = period - elapsed
            if sleep_for > 0:
                time.sleep(sleep_for)

    def _ff_command_period(self) -> float:
        """The client's command period: the running median of the recent arrival
        intervals, clamped to FF2_PERIOD_BOUNDS_S (FF2_DEFAULT_PERIOD_S until
        FF2_PERIOD_SETTLE intervals are known). Logged once when it settles, with a
        warning below 15 Hz (review N1)."""
        if len(self._ff_intervals) < FF2_PERIOD_SETTLE:
            return FF2_DEFAULT_PERIOD_S
        period = float(np.clip(np.median(self._ff_intervals), *FF2_PERIOD_BOUNDS_S))
        if not self._ff_period_logged:
            self._ff_period_logged = True
            logger.info(f"ff2: client command period ~{1e3 * period:.0f} ms ({1.0 / period:.0f} Hz)")
            if period > FF2_WARN_PERIOD_S:
                logger.warning(f"ff2: the client sends at ~{1.0 / period:.0f} Hz (< 15 Hz): the feedforward "
                               f"extrapolates over long gaps; prefer a client rate of 30 Hz")
        return period

    def _setpoint_refusal(self, q: np.ndarray, held: np.ndarray) -> str | None:
        """Why the setpoint gate refuses to send the joint command q (None = send it)."""
        if self._setpoint_gate is None:
            return None
        clip = getattr(self._arm, "clip_to_limits", None)
        if clip is not None:
            q, held = clip(q), clip(held)
        return self._gate_refusal(q, held)

    def _gate_refusal(self, q: np.ndarray, held: np.ndarray) -> str | None:
        """The setpoint gate on exactly this pose (the arm's clamp_gate: the pose it would send)."""
        with self._setpoint_gate_lock:
            return self._setpoint_gate(q, held)

    def _interp_next(self, target: np.ndarray, now: float, cur: np.ndarray | None = None) -> np.ndarray:
        """One interpolator tick: the next joint command from `cur` (default
        _current_cmd_joints, already seeded) toward `target`, or `cur` again when the setpoint
        gate refuses it. Pure state update, no motor write, so a simulator ticking on its own
        clock runs exactly this."""
        if cur is None:
            cur = self._current_cmd_joints
        nxt = self._interp_step(target, now, cur)
        reason = self._setpoint_refusal(nxt, cur)
        if reason is None:
            return nxt
        # Stop here, at rest. The target is left alone (it belongs to the command thread): the
        # next Cartesian command restarts from this pose (_restart_from_blocked_setpoint).
        self._note_setpoint_stop(reason)
        if self._interp_mode == "ff2":
            zero = np.zeros_like(cur)
            self._ff_cmd_vel, self._ff_vel_est, self._ff_raws = zero, zero.copy(), []
            self._ff_written = cur
        return cur

    def _note_setpoint_stop(self, reason: str):
        if self._setpoint_blocked is None:
            self._setpoint_stops += 1
            if self._setpoint_stops <= 3 or self._setpoint_stops % 50 == 0:
                logger.warning(f"Setpoint gate stop #{self._setpoint_stops}: {reason}. The motors hold; the "
                               f"next command starts from here.")
        self._setpoint_blocked = reason

    def _restart_from_blocked_setpoint(self):
        """After a setpoint gate stop, make the stopped command the accepted target (call with
        _cmd_lock held). Otherwise the arm would stay short of a target it cannot reach this way,
        and a command moving away would first have to undo that distance."""
        if self._setpoint_blocked is None or not self._interp_enabled:
            return
        self._setpoint_blocked = None
        cmd = self._current_cmd_joints          # one read: the interp thread / SetTorque replace it
        if cmd is None or self._latest_target_joints is None:
            return
        self._sync_target_from_joints(cmd)
        self._latest_target_joints = cmd.copy()

    def _interp_step(self, target: np.ndarray, now: float, cur: np.ndarray) -> np.ndarray:
        """The filter itself (exp or ff2): the next command from `cur`, not yet gated."""
        if self._interp_mode == "exp":
            # next = cur + alpha * (target - cur)
            return cur + self._interp_alpha * (target - cur)
        zero = np.zeros_like(cur)
        nominal = 1.0 / self._interp_hz
        if cur is not self._ff_written or self._ff_cmd_vel is None:
            # (Re-)seeded elsewhere (start, Reset, torque on, relax-on-contact,
            # sim reset): start at rest, no velocity history.
            self._ff_cmd_vel, self._ff_vel_est, self._ff_raws = zero.copy(), zero.copy(), []
            self._ff_prev_target, self._ff_prev_time, self._ff_last_tick = None, None, None
        # integrate over the REAL tick interval (an oversleeping thread must not
        # bring the lag back, review M3), bounded against a stalled clock
        dt = nominal if self._ff_last_tick is None else min(max(now - self._ff_last_tick, 0.5 * nominal),
                                                             2.0 * nominal)
        self._ff_last_tick = now
        st = self._latest_target_stamped
        t_tgt = st[1] if st is not None and st[0] is target else None     # None: a seed, unstamped
        if self._ff_halt:                    # a rejected command (any guard): no motion past the target
            self._ff_halt = False
            self._ff_vel_est, self._ff_raws = zero.copy(), []
        if target is not self._ff_prev_target:          # a new target (a new array per command)
            prev, t_prev = self._ff_prev_target, self._ff_prev_time
            if t_tgt is not None and t_prev is not None and 0.0 < t_tgt - t_prev <= FF2_MAX_GAP_S:
                self._ff_intervals = (self._ff_intervals + [t_tgt - t_prev])[-FF2_PERIOD_WINDOW:]
            period = self._ff_command_period()
            if (t_tgt is None or prev is None or t_prev is None or not 0.0 <= t_tgt - t_prev <= FF2_MAX_GAP_S
                    or np.abs(target - prev).max() <= FF2_HOLD_EPS_RAD):
                # a seed, a pause (review M1) or a hold: no feedforward at all
                self._ff_vel_est, self._ff_raws = zero.copy(), []
            else:
                # per-command velocity, interval floored (a catch-up burst is not a spike, C1);
                # estimate = median of the last few (a single jump is not fed forward, I2); capped
                self._ff_raws = (self._ff_raws + [(target - prev) / max(t_tgt - t_prev, FF2_MIN_DT_FRAC * period)])
                self._ff_raws = self._ff_raws[-FF2_VEL_MEDIAN:]
                r = np.stack(self._ff_raws)
                if len(r) == FF2_VEL_MEDIAN:
                    est = np.median(r, axis=0)
                elif len(r) == 2:            # start of a motion: the smaller of the two, per joint
                    est = np.where(np.abs(r[0]) < np.abs(r[1]), r[0], r[1])
                    est = np.where(np.sign(r[0]) == np.sign(r[1]), est, 0.0)
                else:
                    est = zero.copy()
                self._ff_vel_est = np.clip(est, -FF2_MAX_VEL_RAD_S, FF2_MAX_VEL_RAD_S)
            self._ff_prev_target, self._ff_prev_time = target, t_tgt
        age = None if t_tgt is None else now - t_tgt
        if age is None or age > FF2_EXTRAP_PERIODS * self._ff_command_period():
            # no newer command in ~1.5 periods (stop, underrun, client gone): settle AT the target (I1)
            self._ff_vel_est, self._ff_raws = zero.copy(), []
            ref, vel_ref = target, zero
        else:
            # the extrapolated reference never leads the target by more than FF2_REF_LEAD_RAD
            lead = np.clip(self._ff_vel_est * max(age, 0.0), -FF2_REF_LEAD_RAD, FF2_REF_LEAD_RAD)
            ref, vel_ref = target + lead, self._ff_vel_est
        # critically damped tracking of (ref, vel_ref); semi-implicit Euler
        acc = FF2_WN ** 2 * (ref - cur) + 2.0 * FF2_WN * (vel_ref - self._ff_cmd_vel)
        self._ff_cmd_vel = self._ff_cmd_vel + acc * dt
        nxt = cur + self._ff_cmd_vel * dt
        # safety net: never lead the last accepted target by more than FF2_MAX_LEAD_RAD
        # in the direction of motion (the guards checked the target, not what lies past it)
        d = np.sign(self._ff_cmd_vel)
        over = (nxt - target) * d - FF2_MAX_LEAD_RAD
        clamp = over > 0.0
        if clamp.any():
            nxt = np.where(clamp, target + d * FF2_MAX_LEAD_RAD, nxt)
            self._ff_cmd_vel = np.where(clamp, vel_ref, self._ff_cmd_vel)
        self._ff_written = nxt
        return nxt

    @contextlib.contextmanager
    def _rollback_on_error(self):
        """Restore the integrator target if the block raises (call with _cmd_lock held).

        The client is told the command failed; a delta left in the target would be
        executed anyway by the next accepted command, and repeated failures (bus
        reads) would add up into one large step."""
        pos, r6d = self._target_pos.copy(), self._target_r6d.copy()
        try:
            yield
        except Exception:
            self._target_pos, self._target_r6d = pos, r6d
            raise

    def SendCartesianDelta(self, request, context):
        resp = self._send_cartesian_delta(request, context)
        if not resp.success:
            # Every rejection (target lead, IK jump, joint gate, IK failure, bad
            # request, frozen): ff2 drops its feedforward, so the setpoint settles
            # AT the last accepted target instead of carrying on past it (review I1).
            self._ff_halt = True
        return resp

    def _send_cartesian_delta(self, request, context):
        try:
            delta_pos = np.array([request.dx, request.dy, request.dz])
            delta_r6d = np.array(request.dr6d)

            if len(delta_r6d) != 6:
                return arm_pb2.ArmCommandResponse(
                    success=False, error=f"dr6d must have 6 values, got {len(delta_r6d)}"
                )
            if self._reset_busy.locked():
                return arm_pb2.ArmCommandResponse(success=False, error="refused: a Reset is running")

            with self._cmd_lock:
                self._restart_from_blocked_setpoint()

            with self._cmd_lock, self._rollback_on_error():
                # Once the IK-jump watchdog latched (or torque is off), the
                # interpolator is disabled and motion is frozen until Reset.
                # Reject outright instead of running IK: solving against the
                # stale pre-latch joint solution just re-trips the watchdog
                # with confusing repeated "would change by N°" errors while
                # the arm isn't moving at all.
                if self._torque_off:
                    return arm_pb2.ArmCommandResponse(
                        success=False, error="motion frozen (torque off) — turn it on with SetTorque")
                if not self._interp_enabled:
                    cause = self._frozen_cause or "IK-jump watchdog latch or torque off"
                    return arm_pb2.ArmCommandResponse(
                        success=False,
                        error=f"motion frozen ({cause}) — call Reset to re-home and re-arm",
                    )

                # Camera-LOCAL frame deltas (Stage-6 convention) applied to
                # the INTEGRATOR target. See sim arm_servicer.SendCartesianDelta
                # for the full math explanation. Crucial: deltas are applied
                # to (_target_pos, _target_r6d), not to the FK-read pose, so
                # the commanded trajectory exactly reproduces the dataset
                # trajectory regardless of arm tracking error.
                R_target = rotation_6d_to_matrix(self._target_r6d)

                prev_target_pos = self._target_pos.copy()
                delta_pos_world = R_target @ delta_pos
                self._target_pos = self._target_pos + delta_pos_world

                # A near-zero dr6d is a "hold" prediction, not a rotation:
                # apply no rotation rather than the noise's arbitrary one,
                # which turns the wrist and trips the IK-jump watchdog.
                R_delta, degenerate = delta_6d_to_matrix(delta_r6d)
                if degenerate:
                    self._degenerate_r6d_count += 1
                    if (self._degenerate_r6d_count <= 3
                            or self._degenerate_r6d_count % 50 == 0):
                        logger.warning(
                            "Degenerate dr6d #%d %s: applying no rotation "
                            "(translation kept).",
                            self._degenerate_r6d_count,
                            np.round(delta_r6d, 3).tolist())
                R_target_new = R_target @ R_delta
                self._target_r6d = rotation_matrix_to_6d(R_target_new).copy()

                # Target-runaway guard, TRIP-ONLY: if this delta would put the
                # target more than the cap ahead of the MEASURED pose (arm in
                # contact / stalled while the open-loop integrator marches on),
                # REJECT the command and roll it back — exactly like the
                # IK-jump watchdog. Never silently modify the target: pulling
                # it toward the measured pose creates a delayed-feedback loop
                # on the reference that corrupts the whole trajectory
                # (measured to drag the arm downward with gravity sag).
                # Deltas that REDUCE the lead (retreats) always pass, so
                # contact stays bounded and corrections act immediately.
                if self._max_target_lead_m > 0:
                    fk_meas = self._kin.forward(self._arm.get_positions())
                    lead_prev = float(np.linalg.norm(prev_target_pos - fk_meas[:3, 3]))
                    lead_new = float(np.linalg.norm(self._target_pos - fk_meas[:3, 3]))
                    if lead_new > self._max_target_lead_m and lead_new > lead_prev:
                        self._lead_clamps += 1
                        self._lead_trip_window = (self._lead_trip_window + [1])[-8:]
                        if self._lead_clamps <= 3 or self._lead_clamps % 50 == 0:
                            logger.warning(
                                f"Target-lead trip #{self._lead_clamps}: rejecting delta — "
                                f"target would be {lead_new * 1000:.0f} mm ahead of the "
                                f"measured pose (cap {self._max_target_lead_m * 1000:.0f} mm). "
                                f"Arm in CONTACT or not tracking; only lead-reducing "
                                f"commands accepted until it catches up."
                            )
                        # RELAX-ON-CONTACT: N consecutive trips = confirmed
                        # contact (not a transient). Pull the pending target
                        # back to the measured pose so the interpolator stops
                        # PRESSING at cap depth — force drops to ~zero, motion
                        # resumes as soon as commands pull away. Event-
                        # triggered only (never fires in free motion), unlike
                        # the removed continuous rubber-band.
                        if sum(self._lead_trip_window) >= 3:
                            self._sync_target_from_robot()
                            self._latest_target_joints = self._arm.get_positions().copy()
                            self._current_cmd_joints = self._latest_target_joints.copy()
                            logger.warning(
                                "CONTACT confirmed (>=3 lead trips in last 8 commands) — "
                                "target relaxed to the measured pose; press force released."
                            )
                            self._lead_trip_window = []
                            return arm_pb2.ArmCommandResponse(
                                success=False,
                                error="contact: target relaxed to measured pose",
                            )
                        self._target_pos = prev_target_pos
                        self._target_r6d = rotation_matrix_to_6d(R_target).copy()
                        return arm_pb2.ArmCommandResponse(
                            success=False,
                            error=f"target lead {lead_new * 1000:.0f}mm > "
                                  f"{self._max_target_lead_m * 1000:.0f}mm cap (contact?)",
                        )
                    self._lead_trip_window = (self._lead_trip_window + [0])[-8:]

                target_tf = np.eye(4)
                target_tf[:3, :3] = R_target_new
                target_tf[:3, 3] = self._target_pos

                # IK seed: prefer the LAST COMMANDED joint config (continuity with
                # the previous IK solution) over the MEASURED joint config (which
                # lags behind by the interpolator e-folding time, ~67 ms at the
                # 50 Hz / alpha=0.3 default). Seeding from measured joints on real
                # makes Placo's frame-task (position weight 100x orientation) flip
                # the wrist toward whichever yaw value matches the lagged seed,
                # which compounds into visible yaw drift edge-by-edge in
                # cartesian_square. Sim doesn't hit this because MuJoCo position
                # controllers track commanded joints tightly, so measured ≈
                # commanded and the seed is already smooth.
                if self._latest_target_joints is not None:
                    ik_seed = self._latest_target_joints
                else:
                    ik_seed = self._arm.get_positions()
                try:
                    target_joints = self._kin.inverse(target_tf, current_joint_positions=ik_seed)
                except Exception as e:
                    # IK blew up (e.g. QP NaN near a singularity). Roll the
                    # delta back — without this the failed delta stays in the
                    # integrator and the target drifts away from every
                    # subsequent solvable command.
                    self._target_pos = prev_target_pos
                    self._target_r6d = rotation_matrix_to_6d(R_target).copy()
                    logger.error(f"IK solve failed ({e}); delta rolled back.")
                    return arm_pb2.ArmCommandResponse(success=False, error=f"IK failed: {e}")

                # IK-jump watchdog: refuse the update if any joint would change
                # by more than `_max_ik_jump_rad` in this single step. Singular
                # configurations (typical wrist alignment) can make Placo flip
                # to a different IK branch within a single inference step, and
                # the per-joint motor clamp + interpolator only soften the speed
                # of that flip, they don't prevent it. Comparing the new
                # solution to the last accepted one catches the branch flip
                # directly and trips the integrator before it propagates.
                # Reference = the IK seed: the last accepted solution, or the
                # MEASURED joints before the first accepted command — so the
                # first command after startup / torque-off is guarded too.
                if self._max_ik_jump_rad > 0:
                    delta_joints = target_joints - ik_seed
                    max_jump = float(np.max(np.abs(delta_joints)))
                    if max_jump > self._max_ik_jump_rad:
                        bad_idx = int(np.argmax(np.abs(delta_joints)))
                        bad_name = self._kin.joint_names[bad_idx]
                        logger.error(
                            f"IK-jump watchdog tripped: joint '{bad_name}' "
                            f"(idx {bad_idx}) would change by "
                            f"{np.rad2deg(delta_joints[bad_idx]):+.1f}° in one step "
                            f"(limit {np.rad2deg(self._max_ik_jump_rad):.1f}°). "
                            f"Rejecting command; integrator NOT updated. "
                            f"Likely singularity branch flip — re-home or "
                            f"raise --max_ik_jump_deg if intentional."
                        )
                        self._ik_jump_violations += 1
                        if self._ik_jump_violations >= self._max_ik_jump_violations:
                            logger.error(
                                f"{self._ik_jump_violations} consecutive "
                                f"IK-jump violations — disabling interpolator "
                                f"and reverting integrator target to last "
                                f"FK pose for safety."
                            )
                            self._pause_interp(hold=True)
                            # Fresh target = FK(measured); the rejected delta
                            # was never applied to it, so no rollback here
                            # (subtracting it would offset the synced target).
                            self._sync_target_from_robot()
                        else:
                            # Undo this Cartesian delta on the integrator so we don't
                            # leak it into the next step's cumulative target.
                            self._target_pos -= delta_pos_world
                            self._target_r6d = rotation_matrix_to_6d(R_target).copy()
                        return arm_pb2.ArmCommandResponse(
                            success=False,
                            error=f"IK jump on '{bad_name}': "
                                  f"{np.rad2deg(delta_joints[bad_idx]):+.1f}°",
                        )
                    # Healthy step — reset the consecutive-violation counter.
                    self._ik_jump_violations = 0

                # Joint gate: an arm-supplied veto on the solution itself,
                # rejected with the same rollback as a jump. The IK-jump
                # watchdog asks "did the solver flip branch?"; this asks "is
                # the place it wants to go allowed?" — which is where a
                # clearance check against a table, a pedestal or a fixture
                # belongs. Kept as a plain callable so the obstacle geometry
                # (MuJoCo) stays out of this package, which the real-hardware
                # drivers import; see gripette_sim.clearance for the
                # implementation that supplies one.
                if self._joint_gate is not None:
                    # ik_seed = the last accepted target (the measured pose before
                    # the first one): what a gate compares with to let the arm
                    # RETREAT. Not the measured pose: an arm sagging toward the
                    # obstacle would make every step into it look like a retreat.
                    reason = self._joint_gate(target_joints, ik_seed)
                    if reason and np.abs(target_joints - ik_seed).max() <= FF2_HOLD_EPS_RAD:
                        # A HOLD inside the margin (the IK re-solves the held pose with float
                        # noise): nothing is pushing, so neither a refusal nor a step toward the
                        # latch. The target stays the same one, so holds cannot creep.
                        self._target_pos = prev_target_pos
                        self._target_r6d = rotation_matrix_to_6d(R_target).copy()
                        return arm_pb2.ArmCommandResponse(success=True)
                    if reason:
                        logger.error(
                            f"joint gate rejected the command: {reason}. "
                            f"Integrator NOT updated.")
                        self._target_pos -= delta_pos_world
                        self._target_r6d = rotation_matrix_to_6d(R_target).copy()
                        # Gate latch: refused without a break for gate_latch_s -> the
                        # policy keeps pushing into the obstacle; latch exactly as the
                        # IK-jump watchdog does (interpolator off, target re-synced to the
                        # measured pose, refused until Reset).
                        now = self._clock()
                        if (self._gate_blocked_since is None
                                or now - self._gate_last_refusal > GATE_LATCH_MAX_GAP_S):
                            self._gate_blocked_since = now
                        self._gate_last_refusal = now
                        blocked_s = now - self._gate_blocked_since
                        if self._gate_latch_s > 0 and blocked_s >= self._gate_latch_s:
                            self._frozen_cause = (f"collision gate latch: every command refused for "
                                                  f"{blocked_s:.1f} s, last: {reason}")
                            logger.error(
                                f"COLLISION GATE LATCH: every command refused for {blocked_s:.1f} s "
                                f"(>= {self._gate_latch_s:.1f} s), last: {reason}. Disabling the "
                                f"interpolator; the arm holds until Reset.")
                            self._pause_interp(hold=True)
                            self._sync_target_from_robot()
                            return arm_pb2.ArmCommandResponse(
                                success=False,
                                error=f"motion frozen ({self._frozen_cause}) — call Reset to re-home and re-arm")
                        return arm_pb2.ArmCommandResponse(
                            success=False, error=f"blocked: {reason}")
                    # ff2 sends commands AHEAD of the accepted target: where the gate
                    # would refuse what lies ahead, drop the feedforward so the arm
                    # settles at the target instead of running through the margin.
                    # Ahead at the faster, per joint, of the speed the command has (its
                    # momentum) and the speed the client asks for: on the first alone,
                    # the feedforward came back as soon as the command had slowed.
                    cmd_vel = self._ff_cmd_vel           # one read: the interp thread replaces it
                    if self._interp_mode == "ff2" and cmd_vel is not None:
                        ask_vel = (target_joints - ik_seed) / self._ff_command_period()
                        vel = np.where(np.abs(ask_vel) > np.abs(cmd_vel), ask_vel, cmd_vel)
                        if self._joint_gate(target_joints + vel * FF2_GATE_LOOKAHEAD_S, None):
                            self._ff_halt = True

                # Re-sync the integrator to what the accepted solution ACTUALLY
                # achieves (the class docstring always promised this; it was
                # never implemented). Exact IK -> FK(IK(target)) == target and
                # this is a no-op, so faithful replay is unchanged. Compromised
                # IK (joint limits, singular region, solver tolerance) -> the
                # target stays on the reachable manifold instead of marching
                # open-loop into unreachable space — measured as 70-120 mm of
                # cmd-vs-meas divergence pinned at the trip-guard cap. Uses
                # COMMANDED joints (deterministic), never measured ones — no
                # feedback of tracking error/gravity sag into the reference.
                fk_cmd = self._kin.forward(target_joints)
                self._target_pos = fk_cmd[:3, 3].copy()
                self._target_r6d = rotation_matrix_to_6d(fk_cmd[:3, :3]).copy()

                # Hand off to the interpolator — no direct motor write. The
                # (target, arrival stamp) pair is published as one tuple first
                # (ff2 pairs them by identity), then the target slot itself.
                new_target = target_joints.copy()
                self._latest_target_stamped = (new_target, self._clock())
                self._latest_target_joints = new_target
                self._gate_blocked_since = None         # accepted: the gate latch timer restarts

            return arm_pb2.ArmCommandResponse(success=True)

        except Exception as e:
            logger.exception("SendCartesianDelta failed")
            return arm_pb2.ArmCommandResponse(success=False, error=str(e))

    def GetArmState(self, request, context):
        """Return the current arm state (FK of measured joints)."""
        arm_joints = self._arm.get_positions()
        tf = self._kin.forward(arm_joints)
        pos = tf[:3, 3]
        r6d = rotation_matrix_to_6d(tf[:3, :3])
        return arm_pb2.ArmState(
            x=float(pos[0]),
            y=float(pos[1]),
            z=float(pos[2]),
            r6d=r6d.tolist(),
            joint_positions=arm_joints.tolist(),
        )

    def Reset(self, request, context):
        """Move the arm smoothly to the home (or specified) joint configuration.

        Pauses the setpoint interpolator for the duration of the linear ramp,
        then resyncs its state to the final pose so it resumes cleanly. If the
        ramp fails or is aborted by a torque-off, the interpolator stays paused
        (motion frozen).

        Cube randomization is a no-op (no physical cube); dummy cube coords are
        returned for API compatibility with the simulator.
        """
        try:
            # Joint count follows the arm (7 on OpenArm, 6 on reBot).
            n_joints = len(request.joint_positions)
            if n_joints == len(self._kin.joint_names):
                target_joints = np.array(request.joint_positions, dtype=np.float64)
            elif n_joints == 0:
                target_joints = self._home_joints.copy()
            else:
                # A malformed request (e.g. a 7-joint pose sent to the 6-DoF
                # reBot) must not silently move the arm HOME either: the
                # client asked for somewhere else and would not expect this.
                return arm_pb2.ResetResponse(
                    success=False,
                    error=f"Reset needs 0 (home) or {len(self._kin.joint_names)} "
                          f"joint positions, got {n_joints}",
                )

            # Refuse NaN/inf BEFORE pausing the interpolator or touching the
            # motors: the drivers' joint-limit clip (`max(lo, min(hi, x))`, in
            # both the OpenArm and the Seeed reBot follower) maps NaN to the
            # UPPER limit, so a NaN target would ramp every joint into its
            # upper stop.
            if not np.all(np.isfinite(target_joints)):
                return arm_pb2.ResetResponse(
                    success=False,
                    error=f"non-finite Reset joint target: {target_joints.tolist()}",
                )

            return self._reset_to(target_joints)

        except Exception as e:
            logger.exception("Reset failed")
            return arm_pb2.ResetResponse(success=False, error=str(e))

    def _reset_to(self, target_joints):
        if not self._reset_busy.acquire(blocking=False):
            return arm_pb2.ResetResponse(success=False, error="Reset refused: another Reset is running")
        try:
            # Snapshot BEFORE taking the lock: a torque-off requested while
            # this Reset waits for (or holds) the lock must abort it.
            torque_off_seq = self._torque_off_seq
            with self._cmd_lock:
                if self._torque_off:
                    # Disabled motors ignore the ramp, and the arm would then jump toward its end
                    # as soon as the torque comes back.
                    return arm_pb2.ResetResponse(
                        success=False,
                        error="Reset refused: the torque is off. Turn it on first (SetTorque): the arm then "
                              "holds where it is, and Reset can move it")
                # Paused under the lock: a SetTorque(enable=True) holding it would switch the
                # interpolator back on under this ramp, and both would drive the motors.
                was_enabled = self._interp_enabled
                self._pause_interp(hold=True)
                start_joints = self._arm.get_positions()

                num_steps = int(RESET_DURATION_S * RESET_HZ)
                dt = 1.0 / RESET_HZ

                refusal = self._reset_path_refusal(start_joints, target_joints, num_steps, torque_off_seq)
                if refusal is not None:
                    # Nothing moved: back to the state before this Reset (a frozen arm stays frozen).
                    if self._torque_off_seq == torque_off_seq:
                        self._interp_enabled = was_enabled
                    logger.error(refusal)
                    return arm_pb2.ResetResponse(success=False, error=refusal)

                logger.info(
                    f"Reset: interpolating over {RESET_DURATION_S}s "
                    f"from {start_joints.round(3).tolist()} to {target_joints.round(3).tolist()}"
                )

                for i in range(1, num_steps + 1):
                    if self._torque_off_seq != torque_off_seq:
                        # SetTorque(False) is waiting for the lock: stop the
                        # ramp now (interpolator stays paused) and let it run.
                        logger.warning("Reset aborted by torque-off request.")
                        return arm_pb2.ResetResponse(
                            success=False, error="Reset aborted: torque disabled"
                        )
                    alpha = i / num_steps
                    interp = start_joints * (1 - alpha) + target_joints * alpha
                    try:
                        self._send(interp)
                    except CommandRefused as e:
                        # blocked or held, and the driver's limited command is too close: let go
                        self._note_failed_reset(e)
                        self._rest_at(e.measured)
                        logger.error(f"Reset stopped {100 * alpha:.0f}% of the way: {e}")
                        return arm_pb2.ResetResponse(
                            success=False,
                            error=f"Reset stopped {100 * alpha:.0f}% of the way, the arm does not follow "
                                  f"(blocked or held?) and is too close: {e}")
                    time.sleep(dt)

                # Resync interp state so it picks up from here without a jump.
                self._current_cmd_joints = target_joints.copy()
                self._latest_target_joints = target_joints.copy()
                # The Cartesian target is the COMMANDED pose, not the measured
                # one: a PD-held arm sags under gravity, and taking the sagged
                # pose as the target made the next command lower the joint
                # target by that sag, so the arm sagged a second time (~8 mm
                # in z on the OpenArm at home, over the first second).
                self._sync_target_from_joints(target_joints)
                # Re-homing un-latches the IK-jump watchdog: fresh count.
                self._ik_jump_violations = 0
                # ... and the collision gate latch: fresh timer.
                self._gate_blocked_since = None
                self._frozen_cause = None
                self._setpoint_blocked = None
                # Re-arm the interpolator ONLY after a complete ramp (no
                # `finally`). If the ramp raised (bus error), the interpolator
                # targets are still the PRE-Reset ones: re-enabling would drive
                # the arm back toward them and silently clear an IK-watchdog
                # latch. Motion stays frozen (arm holds the last ramp setpoint)
                # until a successful Reset or SetTorque(enable=True).
                self._interp_enabled = True

            if self._object_tracker is not None:
                # Repositions the object and records its start height. NOT just
                # a reading: an episode that knocked it off the bench would
                # otherwise leave every later episode with nothing to pick, and
                # a 20-episode run would score them all 0 without saying why.
                cx, cy, cz = self._object_tracker.reset()
                return arm_pb2.ResetResponse(
                    success=True, cube_x=cx, cube_y=cy, cube_z=cz)

            return arm_pb2.ResetResponse(
                success=True,
                cube_x=0.0,
                cube_y=0.0,
                cube_z=0.0,
                error="cube randomization skipped (real robot)",
            )
        except Exception as e:
            self._note_failed_reset(e)
            raise
        finally:
            self._reset_busy.release()

    def _note_failed_reset(self, e: Exception):
        """Name the failed Reset as the reason of the freeze (a latch from before stays the reason)."""
        if not self._interp_enabled and self._frozen_cause is None:
            self._frozen_cause = f"Reset failed: {e}"

    def _reset_path_refusal(self, start, target, num_steps, torque_off_seq) -> str | None:
        """Why the Reset ramp start -> target must not run (None = it may): the setpoint gate on
        every command the ramp would send, each compared with the one before: an arm starting
        inside the margin may leave it, but never turn back toward an obstacle on the way."""
        if self._setpoint_gate is None:
            return None
        held = start
        for i in range(1, num_steps + 1):
            if self._torque_off_seq != torque_off_seq:
                return "Reset aborted: torque disabled"
            a = i / num_steps
            q = start * (1 - a) + target * a
            reason = self._setpoint_refusal(q, held)
            held = q
            if reason:
                return (f"Reset refused, the arm did not move: its straight joint path would come too close "
                        f"{100 * a:.0f}% of the way ({reason}). Support the arm, turn its torque off "
                        f"(SetTorque), move it clear by hand, turn the torque on, then Reset again")
        return None

    def GetSuccessStatus(self, request, context):
        """Was the object picked up?

        With no `object_tracker` — a real robot — there is nothing watching the
        object, so this reports False. That is an absence of evidence, not
        evidence of failure, and a client must not read it as a score.

        With one, `cube_displacement` is the object's VERTICAL rise above where
        Reset left it, and `goal_reached` is whether that clears the tracker's
        threshold. The reading is instantaneous; `evaluate.py` polls it and
        latches, so a lift that is later dropped still counts.
        """
        if self._object_tracker is None:
            return arm_pb2.SuccessStatusResponse(goal_reached=False,
                                                 cube_displacement=0.0)
        reached, lift = self._object_tracker.status()
        return arm_pb2.SuccessStatusResponse(goal_reached=reached,
                                             cube_displacement=lift)

    def SetTorque(self, request, context):
        """Enable/disable motor torque on the whole arm.

        Disable: pauses the setpoint interpolator FIRST (so it stops streaming
        MIT commands), clears its targets, then disables torque on the bus — the
        motors freewheel and the arm FALLS under gravity.

        Enable: re-enables torque and HOLDS the current measured pose (the
        interpolator target is set to the measured joints), so a hand-placed
        arm stays exactly where you put it. The Cartesian integrator is
        resynced to the same pose, so the next delta command continues from
        there with no jump. (Previous behavior — enabled with NO target —
        meant MIT control at zero torque: the arm felt *freer* than when
        disabled, and FELL when released. Counterintuitive and unsafe.)
        """
        try:
            if not request.enable:
                # E-stop path: signal any in-progress Reset ramp to abort and
                # pause the interpolator BEFORE waiting for _cmd_lock, so the
                # wait is at most one ramp step instead of the whole ramp.
                self._torque_off_seq += 1
                self._interp_enabled = False
            elif self._reset_busy.locked():
                return arm_pb2.ArmCommandResponse(
                    success=False, error="refused: a Reset is running")
            with self._cmd_lock:
                if request.enable:
                    refusal = self._past_limit_refusal()
                    if refusal is not None:
                        logger.error(refusal)
                        return arm_pb2.ArmCommandResponse(success=False, error=refusal)
                    last = self._moving_cmd
                    # Nothing may be sent until the target is the held pose: a motor that had
                    # dropped out (fault) and sagged would jump back.
                    self._pause_interp()
                    try:
                        self._arm.set_torque(True)
                        meas = self._arm.get_positions()
                    except Exception:
                        # frozen from here: motors that were on keep their last command, at rest
                        try:
                            last = self._arm.get_positions()
                        except Exception as e:
                            logger.warning(f"No measured pose to rest at: {e}")
                        if last is not None:
                            self._rest_at(last)
                        raise
                    self._current_cmd_joints = meas.copy()
                    self._latest_target_joints = meas.copy()
                    self._sync_target_from_robot()
                    self._ik_jump_violations = 0
                    self._gate_blocked_since = None
                    self._frozen_cause = None
                    self._setpoint_blocked = None
                    self._torque_off = False
                    self._interp_enabled = True
                    logger.info("Torque ENABLED — holding the current pose.")
                else:
                    self._pause_interp()
                    self._torque_off = True
                    self._latest_target_joints = None
                    self._current_cmd_joints = None
                    self._frozen_cause = None            # frozen by the torque now, not by a latch
                    self._arm.set_torque(False)
                    logger.warning("Torque DISABLED — motors freewheeling, arm falls under gravity.")
            return arm_pb2.ArmCommandResponse(success=True)
        except Exception as e:
            logger.exception("SetTorque failed")
            return arm_pb2.ArmCommandResponse(success=False, error=str(e))

    def _past_limit_refusal(self) -> str | None:
        """Why the torque must not come on here (None = it may): see MAX_PAST_LIMIT_DEG."""
        clip = getattr(self._arm, "clip_to_limits", None)
        if clip is None:
            return None
        q = self._arm.get_positions()
        past = np.degrees(q - clip(q))
        i = int(np.argmax(np.abs(past)))
        if abs(past[i]) <= MAX_PAST_LIMIT_DEG:
            return None
        return (f"torque-on refused: joint '{self._kin.joint_names[i]}' is at {np.degrees(q[i]):.0f} deg, "
                f"{abs(past[i]):.0f} deg past its limit, and would be pulled back at once. Move it back by "
                f"hand, then turn the torque on")

    def Ping(self, request, context):
        uptime = time.monotonic() - self._start_time
        return arm_pb2.ArmPingResponse(status="ok", uptime_seconds=uptime)
