"""Evaluate a trained Diffusion Policy on the Gripette simulator over multiple episodes.

Runs repeated episodes with environment reset and randomization.
Auto-detects the observation.state mode (2D gripper-only or 11D relative proprioception)
from the checkpoint.

Usage:
  uv run python examples/evaluate.py \\
      --checkpoint outputs/gripette/diffusion --pose_frame P \\
      --num_episodes 20

  # With debug visualization:
  uv run python examples/evaluate.py \\
      --checkpoint outputs/gripette/diffusion --pose_frame P \\
      --num_episodes 5 --debug
"""

import argparse
import atexit
import logging
import math
import threading
import time
from collections import deque
from functools import partial
from types import SimpleNamespace

import cv2
import grpc
import numpy as np
import torch

from lerobot.policies import make_pre_post_processors
import json as _json
from pathlib import Path as _Path

from lerobot.policies import get_policy_class
from lerobot.configs import PreTrainedConfig


def _load_policy_any(checkpoint: str):
    """Load any LeRobot policy from a checkpoint (local dir or Hub repo id),
    dispatching on the `type` field in its config — the same eval works for
    Diffusion / ACT / Pi0.5 / Pi0Fast.

    VLA-specific handling (mirrors the smoke scripts and the Ficelle server):
    compile is forced OFF (a train-time optimization; on the pi05 port it
    also triggers an inductor dtype crash), and pi05/pi0 weights are cast to
    float32 — their checkpoints are saved bf16, and the pi05 port's flow
    path has a bf16 dtype clash at inference.
    """
    cfg = PreTrainedConfig.from_pretrained(checkpoint)
    if hasattr(cfg, "compile_model"):
        cfg.compile_model = False
    policy = get_policy_class(cfg.type).from_pretrained(checkpoint, config=cfg)
    if cfg.type in ("pi05", "pi0"):
        policy = policy.to(dtype=torch.float32)
    return policy
import placo
from scipy.spatial.transform import Rotation
from openarm_gripette_model import MODEL_DIR, names
from openarm_gripette_simu import Kinematics
from openarm_gripette_simu.rotation import (
    rotation_6d_to_matrix as rotation_6d_to_rotation_matrix_numpy,
    rotation_matrix_to_6d as rotation_matrix_to_rotation_6d_numpy,
)
from grabette_dataset_tools.grasp_projection import GraspProjection, clamp_to_command_limits


# --- Debug frame display (headless-safe) -------------------------------------
# cv2.imshow needs a GUI-enabled OpenCV. The workspace often resolves to
# opencv-python-headless (pulled by lerobot; same cv2 namespace), whose imshow
# raises cv2.error. So --debug shows a live window when a GUI build is present,
# and otherwise falls back to writing numbered frames to disk — either way it
# never crashes the eval.
_DEBUG_GUI = None       # None = untried, True = window works, False = headless
_DEBUG_N = 0
# One sub-folder per eval run, so a new run never overwrites an older one's frames.
_DEBUG_DIR = _Path("eval_debug_frames") / time.strftime("%Y-%m-%d_%H%M%S")


def debug_display(img_bgr):
    """Show one eval frame in a window, or save it if OpenCV has no GUI. Warns once."""
    global _DEBUG_GUI, _DEBUG_N
    if _DEBUG_GUI is not False:
        try:
            cv2.imshow("Evaluation", img_bgr)
            cv2.waitKey(1)
            _DEBUG_GUI = True
            return
        except cv2.error:
            _DEBUG_GUI = False
            _DEBUG_DIR.mkdir(parents=True, exist_ok=True)
            print(f"[--debug] OpenCV has no GUI (headless build); saving frames "
                  f"to {_DEBUG_DIR}/ instead of a live window.", flush=True)
    cv2.imwrite(str(_DEBUG_DIR / f"frame_{_DEBUG_N:05d}.png"), img_bgr)
    _DEBUG_N += 1


def clamp_delta(delta_pos, delta_rot_6d, clamp_pos_m, clamp_rot_rad):
    """Clip a Cartesian-delta action's magnitude (safety test for outlier samples).

    Diffusion samples from the learned action distribution; on the wide v9
    distribution it occasionally draws an outlier delta that drives the
    integrator into a near-singular pose ("explosion"). Clamping the per-step
    position-delta norm and rotation-delta angle caps those outliers. Returns
    (delta_pos, delta_rot_6d, was_clamped).
    """
    was = False
    if clamp_pos_m is not None:
        n = float(np.linalg.norm(delta_pos))
        if n > clamp_pos_m:
            delta_pos = delta_pos * (clamp_pos_m / n)
            was = True
    if clamp_rot_rad is not None:
        R = rotation_6d_to_rotation_matrix_numpy(delta_rot_6d.reshape(1, 6))[0]
        rotvec = Rotation.from_matrix(R).as_rotvec()
        ang = float(np.linalg.norm(rotvec))
        if ang > clamp_rot_rad:
            R = Rotation.from_rotvec(rotvec * (clamp_rot_rad / ang)).as_matrix()
            delta_rot_6d = rotation_matrix_to_rotation_6d_numpy(R.reshape(1, 3, 3))[0]
            was = True
    return delta_pos, delta_rot_6d, was


def apply_grip_gain(g1, g2, gain, ref):
    """Gripper actuator calibration (--grip_gain): scale closure depth around
    the open reference so open stays open and closes deepen.

    The recorded close values are positions of the Grabette's trigger-driven
    linkage squeezing deformable fingertips; the deployed Feetech servo
    chasing the same position numbers delivers less squeeze (position control,
    bounded torque, no force feedback). This maps model-units to
    servo-effective-units at send time.

    At gain 1.0 this MUST be a pure identity: gripper sign/range conventions
    vary by model (the sim models close with NEGATIVE proximal values, real
    models with positive ones) — an unconditional clamp here silently broke
    every sim close to "open" (regression found 2026-07-12 via the sim
    re-eval of diffusion_grabette_simu_release). The clamp only applies to
    gain-scaled values, symmetric so it is convention-agnostic.
    """
    if gain == 1.0:
        return float(g1), float(g2)
    g1 = ref[0] + gain * (g1 - ref[0])
    g2 = ref[1] + gain * (g2 - ref[1])
    return float(np.clip(g1, -1.6, 1.6)), float(np.clip(g2, -1.6, 1.6))


# Gripper joint limits in ROBOT FRAME, mirroring the AUTHORITY —
# gripette.config.Settings.motor{1,2}_max. Use the same radians expression, not
# the rounded values the docs quote (1.484 / 2.025): those are LARGER than the
# real limits, so commands clamped to them are rejected by the service, and the
# error message hides it by printing the limit rounded ("Motor 1 goal 1.484 rad
# outside limits [0.000, 1.484]" — seen on the real gripper 2026-07-28).
# A device may narrow these via GRIPPER_MOTOR*_MIN/MAX; the service remains the
# authority and rejects anything out of range, so this is only a sanity bound.
GRIPPER_LIMITS = ((0.0, math.radians(85)), (0.0, math.radians(116)))


class GripAssist:
    """Load-triggered grip assist for the UNDER-CLOSE failure.

    The policy learned the DEMONSTRATED closing angles — which is where the
    human's fingers sat while PRESSING the object. Replaying that angle on a
    force-blind position servo can leave the fingers stopped just short,
    touching nothing: "parked at angle θ in air" and "pressing the object at
    angle θ" are indistinguishable to the policy, and the dataset gave it no
    force channel to tell them apart (measured on the bench 2026-07-27).

    So leave the policy fully in charge of WHEN to close and WHICH posture to
    use — with a 2-DoF index against a fixed thumb the proximal/distal ratio
    IS the grasp type (fingertip pinch ↔ power wrap), and a fixed target pose
    would both override that choice and risk driving the index into the thumb.
    Intervene ONLY in the one state where the policy demonstrably fails: it
    has SETTLED into a closed pose that is NOT gripping. Then extend the
    closure ALONG THE POLICY'S OWN POSTURE DIRECTION until the load reports
    contact — object-adaptive, so there is no per-object gain to tune —
    bounded by a max extra travel, the joint limits, and the servo torque cap.

    Why load discriminates (bench-verified): while commanding a MODERATE goal
    the empty gripper can reach, a free finger arrives and its load falls to
    ~0, while a finger blocked by an object keeps a position error and its
    load stays pinned near the cap. (Slamming an unreachable goal destroys the
    signal: then BOTH cases stall at the cap. Hence "extend gradually", never
    "drive to max".)

    CRITICAL: load ALONE is a weak test, because there is no torque sensor —
    "load" is a PWM/current proxy, so a MOVING finger reads a nonzero motion
    load whether or not it touches anything (measured while stepping: up to
    ~88; at rest with the jaws free: ~0-24).

    So contact is detected as a STALL — commanded to advance, but not
    advancing, while drawing effort:

        lag = |commanded - measured|  >  assist_lag  AND  load >= threshold

    Bench numbers backing that (rigid object, 25% cap, 0.02 rad steps): free
    motion lag 0.002-0.004 rad with load 0-24; from first contact lag jumps to
    0.014 and GROWS (0.022, 0.031, 0.041, 0.052) while load climbs 72 -> 250.
    Lag is used rather than a raw velocity/ratio because it is rate-robust: a
    blocked finger's lag grows by the commanded increment every tick no matter
    how much time the servo had, whereas an absolute velocity threshold shifts
    with the control-loop rate. The load term keeps the degenerate case honest:
    a limp/disabled servo is also "not moving", but draws nothing, and must NOT
    read as a grasp.

    Readings are debounced (assist_confirm_ticks): one noisy tick must not
    latch GRIPPED, which would leave exactly the under-grip this fixes.

    Detecting contact is not the same as HOLDING: the stall fires at light
    touch (measured on the bench: lag 0.0114, load 64, both barely over
    threshold), and grip force only persists while commanding PAST the object.
    So on contact we press a further `squeeze` before latching — pressing
    0.04-0.08 rad past contact took load 72 -> 250 (the cap) on the bench, and
    the torque cap bounds the force, so this is where a light touch becomes a
    grip that survives a lift.

    States: IDLE → ASSISTING → SQUEEZING → GRIPPED (offset latched; re-assists
    if the load later drops = slip) or EXHAUSTED (no contact within max_extra →
    assist released; re-arms only once the policy opens again, so it cannot
    chatter). A policy command back toward open always releases the assist —
    a deliberate release is honored.
    """

    def __init__(self, load_thresh, ref, min_close=0.15, stable_ticks=5,
                 stable_eps=0.01, step=0.02, max_extra=0.4,
                 dwell_ticks=2, confirm_ticks=2, lag=0.010, settle_eps=0.004,
                 squeeze=0.05, limits=GRIPPER_LIMITS):
        # --- tunables -----------------------------------------------------
        self._thresh = float(load_thresh)          # load floor for "pushing"
        self._ref = np.asarray(ref, dtype=float)   # open pose (--start_gripper)
        self._min_close = float(min_close)         # displacement counting as closing
        self._stable_ticks = int(stable_ticks)     # ticks the CMD must hold steady
        self._stable_eps = float(stable_eps)       # per-tick cmd change = steady
        self._step = float(step)                   # extra closure per increment
        self._max_extra = float(max_extra)         # cap on total extra closure
        self._dwell_ticks = int(dwell_ticks)       # settle ticks after an increment
        self._confirm_ticks = int(confirm_ticks)   # debounce on contact / slip
        self._lag = float(lag)                     # cmd-vs-measured = blocked
        self._settle_eps = float(settle_eps)       # per-tick motion = settled
        self._squeeze = float(squeeze)             # press past contact before latching
        self._limits = limits
        # --- state --------------------------------------------------------
        self.state = "IDLE"
        self.offset = 0.0          # extra closure along the policy's posture
        self.trigger_step = None   # step at which the assist last engaged
        self.n_gripped = 0         # contacts found (telemetry)
        self.n_exhausted = 0       # top-ups that found nothing (telemetry)
        self.lag = self.advance = float("nan")   # last measurements (logging)
        self.why = "init"          # reason for the current state (logging)
        self._squeeze_to = 0.0     # offset to reach while SQUEEZING
        self._dwell = 0
        self._confirm = 0
        self._stable = 0
        self._prev = None          # previous policy command (steadiness test)
        self._meas = None          # previous measured position (settle test)
        self._sent = None          # last pose we actually commanded
        self._armed = True         # cleared after EXHAUSTED until re-open

    def update(self, cmd, load, step=None, meas=None):
        """One tick. cmd = the policy's (prox, distal) goal, load = the
        gripper's (prox, distal) present_load, meas = its measured (prox,
        distal) position (for the stall test; if omitted, falls back to a
        load-only test). Returns the (prox, distal) to actually SEND."""
        cmd = np.asarray(cmd, dtype=float)
        peak = max(abs(float(x)) for x in load) if load is not None else 0.0
        # STALL = the fingers have STOPPED MOVING, short of the pose we
        # commanded, while the motor draws effort. All three terms are needed:
        #   - SETTLED: a finger still travelling to a freshly-commanded pose
        #     legitimately lags a lot and draws cap-level current. Without this
        #     term the transit to the policy's own close reads as contact
        #     (observed on the bench: lag 0.09, load 250, 3 ticks in, zero
        #     top-up). Command-stable is NOT the same as fingers-settled.
        #   - LAG: settled short of the commanded pose = something is in the way
        #     (a finger that simply arrived has ~no lag).
        #   - LOAD: rejects a limp/disabled servo, which is also settled+lagging
        #     but pushing nothing.
        meas_arr = None if meas is None else np.asarray(meas, dtype=float)
        if meas_arr is not None and self._sent is not None and self._meas is not None:
            lag = float(np.max(np.abs(np.asarray(self._sent, dtype=float) - meas_arr)))
            advance = float(np.max(np.abs(meas_arr - self._meas)))
            self.lag, self.advance = lag, advance
            advance_str = f"{advance:.4f}"
            stalled = (advance < self._settle_eps
                       and lag > self._lag
                       and peak >= self._thresh)
        else:
            self.lag = self.advance = float("nan")
            advance_str = "n/a"
            stalled = False if meas_arr is not None else peak >= self._thresh
        if meas_arr is not None:
            self._meas = meas_arr.copy()
        d = cmd - self._ref
        # CONVENTION-AGNOSTIC: "closing" = displaced from the open reference by
        # this much in ANY direction, measured as a magnitude. Current models
        # close POSITIVE, but legacy pre-flip datasets/models close NEGATIVE
        # proximal (the PROXIMAL_CMD_SIGN=-1 server bridge covers the sim side
        # only — it never reaches this client-side logic). Signed tests here
        # would silently never fire for those, and hardcoded sign conventions
        # in shared paths are this project's most recurrent bug class.
        closing = float(np.linalg.norm(d)) >= self._min_close

        # Track "the policy's close has settled" on the COMMAND (its intent),
        # not the position — a blocked finger's position settles even while the
        # policy is still driving deeper.
        if self._prev is not None and float(np.max(np.abs(cmd - self._prev))) < self._stable_eps:
            self._stable += 1
        else:
            self._stable = 0
        self._prev = cmd.copy()

        if not closing:
            # Policy opened (or never closed): release everything, re-arm.
            self.state, self.offset, self._armed = "IDLE", 0.0, True
            self._confirm = self._dwell = 0
            self.why = f"open (|cmd-ref| {float(np.linalg.norm(d)):.3f} < {self._min_close})"
            self._sent = self._clamp(cmd)
            return self._sent

        if self.state == "IDLE":
            if not self._armed:
                self.why = "disarmed (waiting for the policy to open)"
            elif self._stable < self._stable_ticks:
                self.why = f"cmd still moving ({self._stable}/{self._stable_ticks} steady)"
            if self._armed and self._stable >= self._stable_ticks:
                if stalled:
                    self.state = "GRIPPED"      # already gripping — hands off
                    self.n_gripped += 1
                    self.why = "already gripping at the policy's own command"
                else:
                    self.state = "ASSISTING"    # settled but empty — top up
                    self.trigger_step = step
                    self._dwell = self._confirm = 0
                    self.why = "settled closed but not gripping — topping up"
        elif self.state == "ASSISTING":
            # Brief dwell after each increment so the fingers have a chance to
            # move before we judge whether they are stuck (kept small: the stall
            # test already tolerates motion, unlike a bare load threshold).
            if self._dwell < self._dwell_ticks:
                self._dwell += 1
                self.why = f"dwell {self._dwell}/{self._dwell_ticks} after a step"
            elif stalled:
                self._confirm += 1
                if self._confirm >= self._confirm_ticks:
                    # Contact found — but that is only a TOUCH. Press on for
                    # `squeeze` more to develop actual grip force before
                    # latching (bounded by the torque cap and max_extra).
                    self._squeeze_to = min(self.offset + self._squeeze,
                                           self._max_extra)
                    self.why = f"contact confirmed (lag {self.lag:.4f}, load {peak:.0f})"
                    self.state = ("SQUEEZING" if self._squeeze_to > self.offset
                                  else "GRIPPED")
                    if self.state == "GRIPPED":
                        self.n_gripped += 1
                    self._confirm = 0
            elif self.offset + self._step <= self._max_extra:
                self._confirm = 0
                self.offset += self._step
                self._dwell = 0
                self.why = (f"stepping to {self.offset:.3f} (settled={advance_str}, "
                            f"lag {self.lag:.4f}, load {peak:.0f})"
                            if self.lag == self.lag else f"stepping to {self.offset:.3f}")
            else:
                # Nothing within reach: release and wait for the policy to
                # re-approach (it must open first, so this cannot chatter).
                self.state, self.offset, self._armed = "EXHAUSTED", 0.0, False
                self.n_exhausted += 1
                self.why = f"no contact within max_extra {self._max_extra:.3f} — released"
        elif self.state == "SQUEEZING":
            # Press past contact to build grip force, then latch. No load check
            # here: we are deliberately pushing into a known object, and the
            # torque cap is what limits the force.
            if self.offset + self._step <= self._squeeze_to:
                self.offset += self._step
                self.why = f"squeezing to {self._squeeze_to:.3f} (at {self.offset:.3f})"
            else:
                self.state = "GRIPPED"
                self.n_gripped += 1
                self._confirm = 0
                self.why = f"latched at {self.offset:.3f} (load {peak:.0f})"
        elif self.state == "GRIPPED":
            # Slip = the fingers stopped PUSHING (load fell). Deliberately does
            # NOT reuse the `stalled` test: that requires the fingers to be
            # settled, but a gripped finger legitimately keeps creeping while
            # the policy raises its own command or the object beds in. Treating
            # that motion as slip made the assist re-close on a grasp already
            # pushing at the cap, ratcheting the offset 0.18 -> 0.24 -> 0.30 on
            # the real arm (2026-07-28) and tripping the arm's lead guard.
            # Debounced so one noisy reading cannot restart a top-up.
            if peak < self._thresh:
                self._confirm += 1
                self.why = f"grip lost? {self._confirm}/{self._confirm_ticks} (load {peak:.0f})"
                if self._confirm >= self._confirm_ticks:
                    self.state, self._dwell, self._confirm = "ASSISTING", 0, 0
                    self.why = "slip — re-closing"
            else:
                self._confirm = 0
                self.why = f"holding (load {peak:.0f}, lag {self.lag:.4f})"
        elif self.state == "EXHAUSTED":
            # Hold at the policy's own command until it opens (kept explicit so
            # the diagnostic never goes stale while disarmed).
            self.why = "disarmed after finding nothing — waiting for the policy to open"

        out = self._clamp(cmd + self._direction(d) * self.offset)
        self._sent = out            # lag next tick is measured against this
        return out

    def _direction(self, d):
        """Unit vector along the policy's commanded closing posture, so extra
        travel deepens the grasp it chose instead of imposing a pose."""
        n = float(np.linalg.norm(d))
        return d / n if n > 1e-6 else np.zeros_like(d)

    # Stay a hair INSIDE the limit even so: the goal crosses the wire as
    # float32, and a value exactly at the boundary can round up over it.
    _LIMIT_MARGIN = 1e-4

    def _clamp(self, v):
        """Bound travel by MAGNITUDE, preserving sign — so this works for both
        the current positive-closing convention and legacy negative-closing
        models. (The gripette service is the real authority on limits and
        rejects out-of-range goals itself; this only stops the assist from
        driving past the mechanical range.)"""
        return tuple(float(np.clip(v[i],
                                   -(self._limits[i][1] - self._LIMIT_MARGIN),
                                   self._limits[i][1] - self._LIMIT_MARGIN))
                     for i in (0, 1))


logger = logging.getLogger(__name__)

# In-flight gripper RPCs. grpc cancels a call whose future is garbage-collected
# while still running ("Cancelled upon garbage collection"), so a future that
# is not stored dies at the end of the statement and the goal never arrives.
# The tick must not block on the WiFi round trip either.
_gripper_calls = []
_gripper_calls_lock = threading.Lock()


def _send_gripper(stub, command):
    fut = stub.SendMotorCommand.future(command)
    with _gripper_calls_lock:
        _gripper_calls.append(fut)

    def _done(f):
        with _gripper_calls_lock:
            try:
                _gripper_calls.remove(f)
            except ValueError:
                return
        exc = f.exception()
        if exc is not None:
            logger.warning("Gripper command failed: %s", exc)
            return
        resp = f.result()
        if not resp.success:
            logger.warning("Gripper command rejected: %s", resp.error)

    fut.add_done_callback(_done)


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate Gripette policy on simulator")
    p.add_argument("--checkpoint", type=str, default=None, help="Path to trained checkpoint")
    p.add_argument("--policy_addr", type=str, default=None,
                   help="HOST:PORT of a ficelle policy server (websocket transport) OR "
                        "an iroh ticket (zero-config remote, printed by `serve.py "
                        "--transport iroh`); replaces local policy inference at chunk "
                        "granularity (sync cartesian mode only)")
    p.add_argument("--jpeg_quality", type=int, default=None, help="encode images as JPEG at this quality (1-100) before sending")
    p.add_argument("--resize", action="store_true", default=False, help="downscale images to the model's resize resolution before sending (transport-only; requires a server whose policy resizes internally, e.g. diffusion)")
    p.add_argument("--arm_addr", type=str, nargs="+", default=["localhost:50052"],
                   help="ArmService gRPC address. A multi-arm (bimanual) checkpoint takes "
                        "one NAME=HOST:PORT per arm, NAME being the arm's camera prefix "
                        "in the checkpoint (e.g. left=localhost:50052 right=localhost:50053).")
    p.add_argument("--gripper_addr", type=str, nargs="+", default=["localhost:50051"],
                   help="GripperService gRPC address; NAME=HOST:PORT per arm for a "
                        "multi-arm checkpoint, as --arm_addr.")
    p.add_argument("--device", type=str, default="cuda", help="Compute device")
    p.add_argument("--num_episodes", type=int, default=20, help="Number of evaluation episodes")
    p.add_argument("--max_steps", type=int, default=300, help="Max steps per episode")
    p.add_argument("--fps", type=float, default=10.0, help="Control loop frequency")
    p.add_argument("--clamp_pos_mm", type=float, default=None,
                   help="Safety test: clip per-step Cartesian position-delta norm to this (mm). "
                        "Caps outlier samples (e.g. Diffusion 'explosions'). Cartesian only.")
    p.add_argument("--clamp_rot_deg", type=float, default=None,
                   help="Safety test: clip per-step rotation-delta angle to this (deg). Cartesian only.")
    p.add_argument("--translation_gain", type=float, default=1.0,
                   help="Scale the policy's per-step position deltas before sending (rotation untouched). "
                        "Compensates arm over-travel: on the real OpenArm a commanded 40 mm forward moved "
                        "the camera ~48 mm near the start pose, so ~0.85 restores demo-scale motion. "
                        "Applied before --clamp_pos_mm. Cartesian only.")
    p.add_argument("--max_ticks", type=int, default=1,
                   help="Max chunk actions consumed per loop iteration to compensate a "
                        "slow loop (wallclock catch-up). 1 (default) = one action per "
                        "iteration: smooth motion at whatever fraction of demo speed the "
                        "loop achieves. >1 only makes sense if --log_latency shows the "
                        "loop USUALLY holds the target rate: each tick costs ~20 ms "
                        "(send incl. server IK + amortized inference), so a chronically "
                        "slow loop just saturates the cap and moves in violent bursts.")
    p.add_argument("--latch_close", type=float, default=None, metavar="THRESH",
                   help="Async mode: once any gripper command exceeds THRESH, hold the "
                        "running max (the close becomes irreversible). Legitimate for "
                        "end-at-lift datasets where no demo reopens near the object: "
                        "diffusion re-draws its mode at every replan, so a multi-chunk close "
                        "gets undone by the next draw — the latch turns one sampled "
                        "close into a completed one. Suggested: 0.55.")
    p.add_argument("--commit_close", type=float, default=None, metavar="THRESH",
                   help="Async mode: when a drawn chunk's gripper command crosses THRESH "
                        "anywhere in the chunk, execute that chunk TO THE END without "
                        "replanning. The model initiates a close almost only by continuing "
                        "one it observes (measured P(initiate|static pre-grasp) ~ 0-15%% vs "
                        "100%% once the state shows a started close); replanning every few "
                        "ticks executes only chunk heads and re-rolls the decision, so the "
                        "close stays forever in the receding tail. Committing lets the "
                        "fingers actually move; the state feedback then carries the close. "
                        "Complementary to --latch_close. Suggested: 0.55. Also works in "
                        "sync mode (local policies with predict_action_chunk, e.g. ACT): "
                        "a chunk that crosses THRESH within its first --n_action_steps "
                        "actions is queued in full instead of just those.")
    p.add_argument("--async_exec", action="store_true",
                   help="Async execution: a sender thread streams actions to the arm at "
                        "EXACTLY --fps (the demo clock) while inference replans in "
                        "parallel from the freshest camera pair — reproducing the "
                        "training/sim dynamics (demo-speed motion, fresh feedback, no "
                        "pauses). Use --fps 50 to match a 50fps dataset. Gripper-only "
                        "(2D state) cartesian models only; ignores --max_ticks/"
                        "--skip_stale (both are subsumed).")
    p.add_argument("--skip_stale", action="store_true",
                   help="Latency compensation (UMI-style): at each replan, discard the "
                        "chunk-head actions corresponding to motion the arm already "
                        "executed while the observation frame aged (k = frame staleness "
                        "/ loop period). Counters the systematic overshoot ('push through "
                        "the object') caused by planning from a 100-300ms-old frame. "
                        "Diffusion policies only (needs the action queue).")
    p.add_argument("--success_check_freq", type=int, default=10, help="Check success every N steps")
    p.add_argument("--debug", action="store_true", help="Show camera feed during evaluation")
    p.add_argument("--log_gripper", action="store_true",
                   help="Print the gripper command (proximal/distal) sent each step, vs the observed gripper state")
    p.add_argument("--log_deltas", action="store_true",
                   help="Print the exact Cartesian delta sent to the arm each step "
                        "(post-clamp): Δpos per axis + magnitude (mm), rotation-delta "
                        "angle (deg), and the gripper goals.")
    p.add_argument("--ask_success", type=str, default=None, metavar="RESULTS_JSONL",
                   help="REAL-ARM scoring: after each episode, prompt the operator for "
                        "grasp success (y/N) and append {episode, success, steps, "
                        "checkpoint, ...} to this JSONL. Use for A/B sessions — the sim's "
                        "automatic success check is a stub on the real server.")
    p.add_argument("--log_latency", action="store_true",
                   help="Measure the perception→action latency chain each step: true camera "
                        "rate + stale-frame detection (inter-frame server timestamps), frame "
                        "staleness above best-case (buffering), and inference time. Prints a "
                        "per-episode summary. Training data assumes ZERO obs→act lag — if the "
                        "measured lag spans several control periods, the policy is acting on "
                        "the past (symptoms: jerky/oscillating endgame, failed fine alignment).")
    p.add_argument("--dump_obs", type=str, default=None,
                   help="Directory to dump the EXACT observations fed to the policy "
                        "(obs_XXXXX.png, or obs_XXXXX_<arm>.png per arm, + state.jsonl: "
                        "the state, and each arm's measured vs commanded pose, one "
                        "line per step; one subdir per episode). Use with "
                        "--num_episodes 1 for a train/deploy distribution check (ood_check.py).")
    p.add_argument("--no_reset", action="store_true",
                   help="Do NOT move the arm at episode start (skip the server Reset). "
                        "Workflow: torque off, place the arm by hand, torque on "
                        "(set_arm_torque.py — the server resyncs its integrator on "
                        "torque-on), then run with this flag: the episode starts from "
                        "wherever the arm is.")
    p.add_argument("--home_joints", type=float, nargs="+", default=None,
                   metavar="RAD",
                   help="Episode start joint configuration (rad), passed to the arm "
                        "server's Reset - one value per joint, and the count is "
                        "checked against what the arm reports (7 on the OpenArm, "
                        "6 on the reBot). CRITICAL for camera-local-delta policies: the "
                        "deltas are relative, so the start pose ANCHORS the whole "
                        "trajectory — the start CAMERA VIEW must match the demos' "
                        "first frames (position AND pitch). Find it by jogging the arm "
                        "until the live view matches a demo start frame, then reading "
                        "the joints (examples/read_arm_state.py). Default: the server's "
                        "built-in home. Multi-arm checkpoint: every arm's joints, "
                        "concatenated in the checkpoint's arm order (logged at startup).")
    p.add_argument("--return_home", action="store_true",
                   help="After every episode and on exit (normal end, Ctrl-C or crash), "
                        "after reopening the gripper, move the arm back to --home_joints (or the server's "
                        "built-in home) through the server's Reset. Straight joint-space "
                        "ramp: make sure the path is clear.")
    p.add_argument("--home_lift", type=float, default=0.05, metavar="M",
                   help="Before every Reset to home (episode start, --return_home), "
                        "lift the gripper straight up by this much (m), so the "
                        "straight joint-space ramp starts clear of the table. Adds "
                        "~4 s per return on the real arm (a re-sync Reset in place, "
                        "then the lift). Only lifts when the URDF collision meshes show "
                        "no new contact along the way (each arm with itself and, "
                        "bimanual, with the other arm; OpenArm only, a single arm taken "
                        "as the right one). Best-effort: if the lift is skipped or the "
                        "server refuses it, Reset runs from where the arm is. 0 = no lift.")
    p.add_argument("--grip_gain", type=float, default=1.0,
                   help="Actuator calibration for the gripper: scale the model's gripper "
                        "commands around the open reference (--start_gripper), so open "
                        "stays open and CLOSES DEEPEN. The recorded closes are positions "
                        "of the Grabette's trigger linkage squeezing soft fingertips; the "
                        "deployed Feetech servo chasing the same position numbers delivers "
                        "less squeeze (no force feedback). Try 1.3-1.6 if grasps slip. "
                        "Applied at send time, AFTER commit/latch logic (those thresholds "
                        "stay in model units).")
    p.add_argument("--grip_torque_limit", type=float, default=0.0,
                   help="Per-grasp GRIP FORCE CAP as a fraction 0..1 of the servo's max "
                        "torque, applied to BOTH gripper DOFs. 0 (default) = unset = full "
                        "torque = exactly today's behavior. The policy's per-DOF position "
                        "targets are unchanged (they encode grasp SHAPE); the DOF driven "
                        "into the object stalls at this cap, giving an object-size-"
                        "independent, consistent grip force without a shape classifier. "
                        "Force is now the cap, not Kp x position-overshoot — so --grip_gain "
                        "only needs to push the closing target past contact. Real hardware "
                        "only (no-op in sim). Try 0.2-0.4; watch motor{1,2}_load telemetry.")
    p.add_argument("--grip_assist", type=float, default=None, metavar="LOAD_THRESH",
                   help="Load-triggered GRIP ASSIST (sync cartesian mode; the recommended "
                        "fix for the under-close failure — supersedes --latch_close/"
                        "--commit_close/--grip_gain when set; pair with --grip_torque_limit). "
                        "The policy replays the demonstrated closing ANGLE, which is where "
                        "the human's fingers sat while PRESSING the object — on a force-blind "
                        "position servo that can stop just short, touching nothing. This "
                        "watches for the policy SETTLING into a closed pose with LOW load "
                        "(= not gripping) and only then extends the closure ALONG THE "
                        "POLICY'S OWN posture until the load reports contact, so the grasp "
                        "TYPE (pinch vs power wrap) stays the policy's choice. LOAD_THRESH "
                        "is the present_load above which we consider the fingers loaded — "
                        "hardware units (STS3215 ~0-1000, so a few hundred) do NOT match "
                        "sim units (MuJoCo actuator_force): measure both, never reuse a "
                        "threshold across them.")
    p.add_argument("--assist_min_close", type=float, default=0.15,
                   help="--grip_assist: the policy command must exceed --start_gripper by "
                        "this much (rad, either DOF) to count as 'closing' — below it the "
                        "assist releases and re-arms (a deliberate open is always honored).")
    p.add_argument("--assist_stable_ticks", type=int, default=5,
                   help="--grip_assist: consecutive ticks the policy's gripper command must "
                        "hold steady before the assist may engage. Guards against firing "
                        "mid-approach; raise it if you see it trigger while still moving.")
    p.add_argument("--assist_stable_eps", type=float, default=0.01,
                   help="--grip_assist: per-tick command change (rad) below which the "
                        "command counts as steady.")
    p.add_argument("--assist_step", type=float, default=0.02,
                   help="--grip_assist: extra closure added per tick (rad) while topping up. "
                        "Smaller = gentler approach to contact.")
    p.add_argument("--assist_lag", type=float, default=0.010,
                   help="--grip_assist: STALL threshold (rad). Contact = the fingers lag the\n                        commanded pose by more than this WHILE drawing load (>= LOAD_THRESH).\n                        Measured on the real gripper at 25%% cap: free motion lags\n                        0.002-0.004 rad, first contact 0.014 and growing — so ~0.010 sits\n                        mid-gap. Rate-robust (a blocked finger's lag grows every tick),\n                        unlike an absolute velocity threshold.")
    p.add_argument("--assist_log", type=str, default=None, metavar="FILE",
                   help="--grip_assist: append a per-tick JSONL trace (model vs sent gripper "
                        "command, observed position, load, assist state/offset/lag/advance and "
                        "the reason for it) — the record needed to debug a grasp attempt "
                        "offline. One file per session; episodes are delimited by the step "
                        "counter restarting.")
    p.add_argument("--assist_squeeze", type=float, default=0.05,
                   help="--grip_assist: extra closure (rad) to press PAST contact before "
                        "latching. Contact fires at a light touch, and grip force only "
                        "persists while commanding past the object — measured on the bench, "
                        "pressing 0.04-0.08 past contact took load 72 -> 250 (cap). The "
                        "torque cap bounds the force. 0 = latch at first touch.")
    p.add_argument("--assist_settle_eps", type=float, default=0.004,
                   help="--grip_assist: per-tick measured movement (rad) below which the "
                        "fingers count as SETTLED. Contact is only judged once settled — a "
                        "finger still travelling to a new commanded pose lags a lot and "
                        "draws cap current, which would otherwise read as contact.")
    p.add_argument("--assist_dwell_ticks", type=int, default=2,
                   help="--grip_assist: ticks to WAIT after each increment before trusting "
                        "the load reading. These servos have no torque sensor — a MOVING "
                        "finger reads a nonzero motion load whether or not it touches "
                        "anything, so the reading is only meaningful once settled.")
    p.add_argument("--assist_confirm_ticks", type=int, default=2,
                   help="--grip_assist: consecutive settled readings needed to accept "
                        "contact (and, once gripped, to accept a slip). Debounces the noisy "
                        "load register — one spurious tick would otherwise latch a grasp "
                        "that isn't there.")
    p.add_argument("--assist_max_extra", type=float, default=0.4,
                   help="--grip_assist: max total extra closure (rad) beyond the policy's "
                        "command. Reaching it without contact = nothing in the jaws → the "
                        "assist releases until the policy re-approaches.")
    p.add_argument("--chunk_relative", choices=["auto", "on", "off"], default="auto",
                   help="Policy trained with chunk-relative actions (each action is "
                        "an offset from the chunk's reference pose, composed into "
                        "its frame) rather than per-step deltas. 8D actions. "
                        "'auto' reads the checkpoint's processor config, which is "
                        "exact — the step is either registered there or it is not.")
    p.add_argument("--pose_frame", choices=["P", "cad_oak_l"], default=None,
                   help="OPENARM ONLY (a 7-joint arm). Pose frame of the policy's Cartesian "
                        "actions/states. The OpenArm servers drive P (since #42 N2); a "
                        "cad_oak_l policy (pre-N2 OpenArm sim data, OAK-era real data) has "
                        "its deltas and poses converted to P at the arm stub. Default: the "
                        "training dataset's meta/pose_frame.json tag (local checkpoint); "
                        "without one an OpenArm eval refuses. Other arms (the reBot, whose "
                        "server drives oak_l): no conversion, flag not needed, cad_oak_l is "
                        "an error. Not needed for joint-space policies.")
    p.add_argument("--grasp_projection", choices=["auto", "on", "off"], default="auto",
                   help="Interpret the policy's last two action channels as "
                        "(strategy, closure) from the grasp projection rather than "
                        "raw joint angles, decoding them to angles before sending. "
                        "'auto' inspects the checkpoint's saved normaliser ranges "
                        "(projected channels are 0..1, raw angles reach ~1.6 rad) "
                        "and logs what it decided. Override with on/off if a raw "
                        "dataset happens to stay under 1 rad on both joints.")
    p.add_argument("--start_gripper", type=float, nargs="+", default=[0.0, 0.0],
                   metavar="RAD",
                   help="Gripper opening commanded at each episode start. MUST match the "
                        "demos' typical first-frame state, or the policy starts conditioned "
                        "on an out-of-distribution gripper state. Sim datasets start fully "
                        "open (0 0, the default); real Grabette demos start partially "
                        "squeezed (e.g. 0.40 0.30 for the pick-can dataset — check with "
                        "ood_check.py / the dataset's first-frame stats). PROX DIST, or "
                        "one pair per arm (checkpoint arm order) for a multi-arm checkpoint.")
    p.add_argument(
        "--n_action_steps",
        type=int,
        default=None,
        help="Override the checkpoint's n_action_steps at inference (re-planning "
        "cadence). 1 = re-infer every step (tightest closed loop). Lower values "
        "help policies that drift open-loop (notably ACT). None = use checkpoint value.",
    )
    p.add_argument(
        "--task",
        type=str,
        default="grasp and lift cube",
        help="Language task string for VLA policies (Pi0/Pi0Fast/Pi0.5). Ignored "
        "by Diffusion/ACT. Should match (cleaned) the task used at training time "
        "— the dataset's task was 'grasp_and_lift_cube', which the Pi0Fast "
        "processor cleans to 'grasp and lift cube'.",
    )
    args = p.parse_args()
    if args.checkpoint is None and args.policy_addr is None:
        p.error("either --checkpoint or --policy_addr is required")
    if args.grip_assist is not None and args.async_exec:
        p.error("--grip_assist is sync-mode only (not --async_exec)")
    if len(args.start_gripper) % 2:
        p.error("--start_gripper takes PROX DIST pairs")
    return args


class CameraStream:
    """Persistent camera reader: one background thread always holds the LATEST
    decoded frame of one gripette.

    Why a background reader: the previous per-step pattern (open a fresh gRPC
    stream, block for its next emission) cost 180-330 ms per observation —
    measured to silently run the whole control loop at ~5 Hz instead of 50,
    executing the policy in slow-motion with target hops (jerky arm, failed
    fine alignment).

    Why it polls GetLatestFrame rather than reading StreamState: StreamState
    sends EVERY frame, so whenever the link carries fewer frames/s than the
    camera makes (two gripettes at 30 fps on one 2.4 GHz channel), the unsent
    frames queue on the server and the newest one we see falls seconds behind
    — measured 2026-12-08: 0.8-2.4 s median, 4.8 s max, with this reader
    draining as fast as frames arrived. GetLatestFrame (gripette service,
    grabette#270) returns the newest frame when asked: on a slow link we get
    fewer frames, but each is ~100 ms old. A service without it (the
    simulator, an older gripette) gets the StreamState reader, with a warning.

    get() returns (img_rgb, gripper, frame_ts_ms) instantly. frame_ts_ms is the
    SERVER's clock (ms since service start; the frame's exposure time on a
    patched gripette): inter-frame deltas give the true camera rate, and an
    unchanged value marks a stale (already-consumed) frame. Its age on the
    local clock comes from a Ping-based clock offset (frame_age_s()).
    """

    # A live camera delivers 15-30 Hz with hiccups <0.5 s; no NEW frame for
    # this long is a DEAD/FROZEN stream. A policy fed a frozen frame runs
    # open-loop while the arm keeps integrating deltas ("crazy arm",
    # 2026-07-16) — that must be a hard stop, not a log line.
    STALE_LIMIT_S = 2.0
    # New frames can keep ARRIVING while each one is old (a backlog), which
    # STALE_LIMIT_S cannot see. This bounds the age of the frame itself, since
    # exposure: normal is ~80-130 ms over Wi-Fi, ~230 ms worst seen; above this
    # the policy acts on the past and the episode is stopped.
    MAX_FRAME_AGE_S = 1.0
    # The Pi's clock and ours drift apart (tens of ppm: a few ms per minute),
    # so the offset is re-measured this often. Not more: the Pings run on the
    # reader thread and pause frame fetching while they do (~3 round trips).
    CLOCK_OFFSET_REFRESH_S = 30.0

    def __init__(self, gripper_stub, gripper_pb2):
        self._stub = gripper_stub
        self._pb2 = gripper_pb2
        # Cleared on the first UNIMPLEMENTED answer: StreamState fallback.
        self._use_latest = True
        self._lock = threading.Lock()
        self._latest = None
        self._latest_sequence = None  # server sequence of self._latest
        # Decoded present_load telemetry, kept separate from the policy state
        # tuple (must NOT enter the observation — it would change obs dim).
        self._latest_load = (0.0, 0.0)
        self._last_frame_wall = None  # local monotonic time of the last frame
        # local monotonic - server clock (s); None until first measured
        self._clock_offset_s = None
        self._offset_measured_wall = float("-inf")
        self._bad_frames = 0  # undecodable-payload counter (rate-limits the log)
        # Short history of recent frames (newest last) so consumers can build
        # a 2-observation pair (the policy is n_obs_steps=2: it conditions on
        # inter-frame motion). 8 frames ≈ 0.4 s at 20 Hz.
        self._history = []
        self._ready = threading.Event()
        self._stop = False
        self._thread = threading.Thread(target=self._reader, daemon=True)
        self._thread.start()

    def _reader(self):
        while not self._stop:
            try:
                if self._use_latest:
                    self._poll_latest()
                else:
                    self._read_stream()
            except grpc.RpcError as e:
                if self._use_latest and e.code() == grpc.StatusCode.UNIMPLEMENTED:
                    logger.warning(
                        "This gripette service has no GetLatestFrame (simulator or "
                        "older gripette): falling back to StreamState, whose "
                        "frames fall seconds behind on a slow network.")
                    self._use_latest = False
                elif not self._stop:
                    logger.warning(f"Camera stream dropped ({e}); reconnecting...")
                    time.sleep(0.2)
            except Exception as e:  # noqa: BLE001 — stream drop: reconnect
                if not self._stop:
                    logger.warning(f"Camera stream dropped ({e}); reconnecting...")
                    time.sleep(0.2)

    def _poll_latest(self):
        """Ask for the newest frame as soon as the previous one is in."""
        while not self._stop:
            self._refresh_clock_offset()
            frame = self._stub.GetLatestFrame(self._pb2.LatestFrameRequest(), timeout=1.0)
            if frame.sequence == self._latest_sequence:
                # Asked faster than the camera produces: wait a bit.
                time.sleep(0.005)
                continue
            self._ingest(frame)

    def _read_stream(self):
        for frame in self._stub.StreamState(self._pb2.StreamRequest()):
            if self._stop:
                return
            self._refresh_clock_offset()
            self._ingest(frame)

    def _refresh_clock_offset(self):
        """Measure local-minus-server clock offset from a few Pings (the one
        with the shortest round trip wins; error is at most half of it).
        Ping's uptime and frame timestamps use the same server clock."""
        if time.monotonic() - self._offset_measured_wall < self.CLOCK_OFFSET_REFRESH_S:
            return
        best = None
        for _ in range(3):
            t0 = time.monotonic()
            resp = self._stub.Ping(self._pb2.PingRequest(), timeout=1.0)
            t1 = time.monotonic()
            if best is None or t1 - t0 < best[0]:
                best = (t1 - t0, (t0 + t1) / 2 - resp.uptime_seconds)
        with self._lock:
            self._clock_offset_s = best[1]
        self._offset_measured_wall = time.monotonic()

    def _ingest(self, frame):
        img_bgr = (cv2.imdecode(
            np.frombuffer(frame.jpeg_data, np.uint8), cv2.IMREAD_COLOR)
            if len(frame.jpeg_data) else None)
        if img_bgr is None:
            # Service up but camera not producing images (empty or corrupt
            # JPEG payload). Do NOT crash-reconnect-churn: keep reading motor
            # state messages; the staleness watchdog in get()/get_pair() turns
            # this into a hard, explained stop on the consumer side.
            self._bad_frames += 1
            if self._bad_frames % 30 == 1:  # ~1 log/s at 30 Hz
                logger.error(
                    "Camera frame has no decodable image (empty/"
                    "corrupt JPEG) — is the Gripette camera actually "
                    "streaming? (GRIPPER_CAMERA_MODE, service logs)")
            return
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        gripper = np.array(
            [frame.motor_state.motor1_position,
             frame.motor_state.motor2_position],
            dtype=np.float32,
        )
        with self._lock:
            self._latest = (img_rgb, gripper, float(frame.timestamp_ms))
            self._latest_sequence = frame.sequence
            self._latest_load = (float(frame.motor_state.motor1_load),
                                 float(frame.motor_state.motor2_load))
            self._last_frame_wall = time.monotonic()
            self._history.append(self._latest)
            if len(self._history) > 8:
                self._history.pop(0)
        self._ready.set()

    def frame_age_s(self):
        """Age of the newest frame on the local clock: since its exposure on a
        patched gripette, since its capture on an older one or the sim."""
        with self._lock:
            return (time.monotonic() - self._clock_offset_s
                    - self._latest[2] / 1000.0)

    def _check_fresh(self, timeout: float):
        """Hard safety gate for every frame handed to the policy: raise with an
        actionable message if the camera never streamed, or streamed once and
        FROZE (the classic failure: gripper service up, camera module not
        started — the old code silently served the last frame forever and the
        policy ran open-loop)."""
        if not self._ready.wait(timeout):
            raise RuntimeError(
                f"No frame from the Gripette camera within {timeout:.0f}s — the "
                "service answered but the camera is not streaming. Check the "
                "gripette service: GRIPPER_CAMERA_MODE=video, camera cable, "
                "service logs (journalctl -u gripette).")
        with self._lock:
            age = time.monotonic() - self._last_frame_wall
        if age > self.STALE_LIMIT_S:
            raise RuntimeError(
                f"Camera stream FROZEN: newest frame is {age:.1f}s old "
                f"(limit {self.STALE_LIMIT_S:.0f}s). Refusing to feed a stale "
                "image to the policy — the arm would run open-loop. Check the "
                "gripette camera service, then restart the episode.")
        frame_age = self.frame_age_s()
        if frame_age > self.MAX_FRAME_AGE_S:
            raise RuntimeError(
                f"Camera frame is {frame_age:.1f}s old (limit "
                f"{self.MAX_FRAME_AGE_S:.1f}s): frames still arrive, but late — "
                "the network cannot carry the camera stream. Refusing to feed "
                "the policy the past. Check the WiFi (ping the gripette), or "
                "lower GRIPPER_STREAM_HZ / GRIPPER_JPEG_QUALITY on the gripette.")

    def get(self, timeout: float = 5.0):
        self._check_fresh(timeout)
        with self._lock:
            return self._latest

    def get_load(self):
        """Latest decoded gripper present_load (motor1, motor2). Telemetry
        only — 0 in sim, real effort on hardware."""
        with self._lock:
            return self._latest_load

    def get_pair(self, timeout: float = 5.0):
        """Return (previous_frame, latest_frame) — the two most recent DISTINCT
        camera frames, each (img_rgb, gripper, ts_ms). The closest available
        approximation of the 20 ms-spaced observation pair the policy was
        trained on (camera period sets the floor). Duplicates latest if only
        one frame exists yet."""
        self._check_fresh(timeout)
        with self._lock:
            now = self._history[-1]
            prev = self._history[-2] if len(self._history) >= 2 else now
            return prev, now

    def stop(self):
        self._stop = True


class ChunkExecutor:
    """Async executor: streams per-tick actions to the arm at EXACTLY `fps`
    from a replaceable chunk, while inference replans in parallel.

    Why: the training data is 50 fps and one action = one 20 ms tick. A
    synchronous observe-infer-act loop can never hold 50 Hz (inference alone
    is ~80 ms), so motion runs at a fraction of demo speed and the policy
    sees dynamics it was never trained on. Here the sender thread paces the
    demo clock; submit() swaps in a fresher chunk whenever one is ready
    (receding horizon), skipping the chunk-head actions that duplicate motion
    already executed since the observation was captured.
    """

    def __init__(self, arm_stub, arm_pb2, gripper_stub, gripper_pb2, fps,
                 clamp_pos_m=None, clamp_rot_rad=None, translation_gain=1.0,
                 start_pos=None, start_rot=None, latch_close=None,
                 grip_gain=1.0, grip_ref=(0.0, 0.0), grip_torque_limit=0.0):
        self._arm_stub = arm_stub
        self._arm_pb2 = arm_pb2
        self._gripper_stub = gripper_stub
        self._gripper_pb2 = gripper_pb2
        self._dt = 1.0 / fps
        self._clamp_pos_m = clamp_pos_m
        self._clamp_rot_rad = clamp_rot_rad
        self._translation_gain = translation_gain
        self._lock = threading.Lock()
        self._chunk = []
        self._i = 0
        # Integrated COMMANDED pose (world frame), seeded from the start FK:
        # p += R @ dp ; R = R @ R_delta for every ACCEPTED delta — what the
        # arm SHOULD have done. Compared to measured FK it quantifies
        # tracking gain/lag/overshoot (telemetry, read via cmd_pose()).
        self._p_cmd = start_pos.copy() if start_pos is not None else None
        self._R_cmd = start_rot.copy() if start_rot is not None else None
        # Close-latch: in end-at-lift datasets, closing is IRREVERSIBLE by
        # construction (no demo reopens near the object) — but diffusion
        # re-draws its mode every replan, so a close that needs several
        # consecutive chunks gets undone by the next draw (measured: distal
        # 0.86 for one chunk, then reopened). Once any gripper command
        # exceeds the threshold, hold the running max — one sampled close
        # becomes a completed close.
        self._latch_close = latch_close
        self._grip_latch = None
        self.latched_at_tick = None
        self._grip_gain = grip_gain
        self._grip_ref = grip_ref
        self._grip_torque_limit = grip_torque_limit
        # Counters (int reads/writes are atomic under the GIL).
        self.sent_count = 0   # ticks consumed — the executor's clock
        self.underruns = 0    # ticks with no action available (inference late)
        self.n_rejected = 0
        self.n_clamped = 0
        self.frozen = None    # set to the error string on watchdog latch
        self._stop = False
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def submit(self, chunk, skip):
        """Replace the current chunk. `skip` = ticks executed since the obs
        that generated this chunk was captured — those actions describe motion
        already done, so they are dropped (always keep at least one action).
        Returns the number actually skipped."""
        with self._lock:
            k = int(np.clip(skip, 0, max(len(chunk) - 1, 0)))
            self._chunk = chunk[k:]
            self._i = 0
        return k

    def remaining(self):
        """Actions of the current chunk not yet sent (thread-safe)."""
        with self._lock:
            return max(len(self._chunk) - self._i, 0)

    def _run(self):
        next_t = time.monotonic()
        while not self._stop:
            a = None
            with self._lock:
                if self._i < len(self._chunk):
                    a = self._chunk[self._i]
                    self._i += 1
            if a is None:
                self.underruns += 1
            else:
                dp, dr6, grip = a[:3] * self._translation_gain, a[3:9], a[9:]
                if self._clamp_pos_m is not None or self._clamp_rot_rad is not None:
                    dp, dr6, was = clamp_delta(dp, dr6, self._clamp_pos_m, self._clamp_rot_rad)
                    self.n_clamped += int(was)
                try:
                    resp = self._arm_stub.SendCartesianDelta(
                        self._arm_pb2.CartesianDelta(
                            dx=float(dp[0]), dy=float(dp[1]), dz=float(dp[2]),
                            dr6d=dr6.tolist(),
                        )
                    )
                    if not resp.success:
                        self.n_rejected += 1
                        if "frozen" in resp.error:
                            self.frozen = resp.error
                            return
                    elif self._p_cmd is not None:
                        R_i = rotation_6d_to_rotation_matrix_numpy(np.asarray(dr6).reshape(1, 6))[0]
                        with self._lock:
                            self._p_cmd = self._p_cmd + self._R_cmd @ dp
                            self._R_cmd = self._R_cmd @ R_i
                    g1 = float(grip[0])
                    g2 = float(grip[1]) if len(grip) > 1 else 0.0
                    if self._latch_close is not None:
                        if self._grip_latch is None and max(g1, g2) > self._latch_close:
                            self._grip_latch = [g1, g2]
                            self.latched_at_tick = self.sent_count
                        if self._grip_latch is not None:
                            self._grip_latch = [max(self._grip_latch[0], g1),
                                                max(self._grip_latch[1], g2)]
                            g1, g2 = self._grip_latch
                    # Gain AFTER latch: latch/commit thresholds are in model
                    # units; the gain is actuator calibration at send time.
                    g1, g2 = apply_grip_gain(g1, g2, self._grip_gain, self._grip_ref)
                    # Do not block: a WiFi round trip to the Pi would eat the tick.
                    # Do not drop the future either — see _send_gripper.
                    _send_gripper(
                        self._gripper_stub,
                        self._gripper_pb2.MotorCommand(
                            motor1_goal=g1, motor2_goal=g2,
                            motor1_torque_limit=self._grip_torque_limit,
                            motor2_torque_limit=self._grip_torque_limit,
                        ),
                    )
                except Exception as e:  # noqa: BLE001 — surface, don't die silently
                    logger.warning(f"Executor send failed: {e}")
                self.sent_count += 1
            next_t += self._dt
            sleep_for = next_t - time.monotonic()
            if sleep_for > 0:
                time.sleep(sleep_for)
            elif sleep_for < -0.2:  # long stall (GIL/debugger) — resync, don't burst
                next_t = time.monotonic()

    def cmd_pose(self):
        with self._lock:
            return (None, None) if self._p_cmd is None else (self._p_cmd.copy(), self._R_cmd.copy())

    def stop(self):
        self._stop = True
        self._thread.join(timeout=2.0)


def capture_start_pose(arm_stub, arm_pb2):
    """Capture the EE pose at episode start for relative proprioception."""
    arm_state = arm_stub.GetArmState(arm_pb2.GetArmStateRequest())
    start_pos = np.array([arm_state.x, arm_state.y, arm_state.z], dtype=np.float32)
    start_r6d = np.array(list(arm_state.r6d), dtype=np.float32)
    start_rot = rotation_6d_to_rotation_matrix_numpy(start_r6d.reshape(1, 6))[0]
    return start_pos, start_rot


LIFT_STEP_M = 0.005  # per SendCartesianDelta, one per control tick
LIFT_SETTLE_S = 0.5  # let the interpolator reach the lifted pose before Reset
LIFT_CHECK_STEP_M = 0.01  # spacing of the lift waypoints checked for collisions


class LiftCollisionCheck:
    """Would lifting one OpenArm straight up bring two of its links, or the two
    arms, into contact?

    Checked on the URDF collision meshes (placo): the arm's own model, or the
    bimanual one when there are two arms. The lift is followed through IK in
    LIFT_CHECK_STEP_M waypoints, the other arm held where it is. Link pairs
    already in contact at the neutral pose (meshes overlapping at the joints) or
    before the lift are not counted: only a contact the lift creates is.
    """

    def __init__(self, arm_stubs, arm_pb2, sides, lift_m):
        self.arm_stubs, self.arm_pb2, self.sides, self.lift_m = arm_stubs, arm_pb2, sides, lift_m
        self.kins = {s: Kinematics(side=s) for s in sides}
        self.robot = (self.kins[sides[0]].robot if len(sides) == 1
                      else placo.RobotWrapper(str(MODEL_DIR / "openarm_bimanual")))
        self.robot.update_kinematics()
        self.neutral = self._contacts()

    @classmethod
    def for_arms(cls, arm_stubs, arm_pb2, arms, lift_m):
        """The check for these arms, or None (no lift) where no URDF describes
        them: not a 7-joint OpenArm, or arms not named left/right. One arm is
        taken to be the right one, the arm server's default side."""
        if lift_m <= 0:
            return None
        sides = [{"left": "l", "right": "r"}.get(a) for a in arms] if arms else ["r"]
        dof = len(arm_stubs[0].GetArmState(arm_pb2.GetArmStateRequest()).joint_positions)
        if None in sides or dof != 7:
            logger.warning("--home_lift: no URDF collision model for these arms, no lift")
            return None
        return cls(arm_stubs, arm_pb2, sides, lift_m)

    def _contacts(self):
        return {tuple(sorted((c.bodyA, c.bodyB))) for c in self.robot.self_collisions(False)}

    def _set(self, side, q):
        for name, v in zip(names.arm_joints(side), q):
            self.robot.set_joint(name, float(v))
        self.robot.update_kinematics()

    def __call__(self, i):
        """The contact lifting arm i would create, or None."""
        for side, stub in zip(self.sides, self.arm_stubs):
            self._set(side, stub.GetArmState(self.arm_pb2.GetArmStateRequest()).joint_positions)
        allowed = self.neutral | self._contacts()
        side = self.sides[i]
        kin = self.kins[side]
        q = np.array([self.robot.get_joint(n) for n in names.arm_joints(side)])
        start = kin.forward(q)
        n = math.ceil(self.lift_m / LIFT_CHECK_STEP_M)
        for k in range(1, n + 1):
            target = start.copy()
            target[2, 3] += self.lift_m * k / n
            q = kin.inverse(target, q)
            at = f"+{self.lift_m * k / n * 1000:.0f} mm"
            if np.linalg.norm(kin.forward(q)[:3, 3] - target[:3, 3]) > 0.005:
                return f"lift out of IK reach at {at}"
            self._set(side, q)
            new = self._contacts() - allowed
            if new:
                return f"{' / '.join(min(new))} in contact at {at}"
        return None


def lift_then_reset(arm_stub, arm_pb2, home_joints, lift_m, fps, lift_check=None):
    """Lift the gripper straight up by lift_m, then Reset to home_joints (None =
    the server's home).

    Reset is a straight joint-space ramp from wherever the episode ended, which
    can drag the gripper along the table. Starting it higher keeps it clear.
    The lift only runs when lift_check (no argument -> the contact the lift
    would create, or None) clears it. Best-effort: a skipped or refused lift
    only warns, and the Reset runs anyway, as it did before the lift existed.
    """
    if lift_m > 0:
        reason = lift_check() if lift_check is not None else "no collision check"
        if reason is not None:
            logger.warning(f"No lift before Reset: {reason}")
            lift_m = 0.0
    if lift_m > 0:
        # Re-sync first: a Reset to the measured joints (no motion, ~3 s on the
        # real server). The lift moves the server's integrated TARGET, which
        # after an episode pressing on the table sits below the gripper (up to
        # the server's target-lead cap, 50 mm); lifting it would first only
        # undo that lead. The Reset also clears a motion freeze (IK-jump
        # watchdog), which would otherwise refuse the lift.
        state = arm_stub.GetArmState(arm_pb2.GetArmStateRequest())
        resync = arm_stub.Reset(arm_pb2.ResetRequest(joint_positions=list(state.joint_positions)))
        if not resync.success:
            logger.warning(f"Re-sync before the lift failed ({resync.error}): no lift")
            lift_m = 0.0
    if lift_m > 0:
        state = arm_stub.GetArmState(arm_pb2.GetArmStateRequest())
        rot = rotation_6d_to_rotation_matrix_numpy(np.array(list(state.r6d)).reshape(1, 6))[0]
        # Deltas are camera-local (the server applies R @ delta): express
        # world-up in the camera frame.
        up = rot.T @ np.array([0.0, 0.0, 1.0])
        no_rot = rotation_matrix_to_rotation_6d_numpy(np.eye(3)[None])[0].tolist()
        n = math.ceil(lift_m / LIFT_STEP_M)
        dp = up * lift_m / n
        for _ in range(n):
            resp = arm_stub.SendCartesianDelta(arm_pb2.CartesianDelta(
                dx=float(dp[0]), dy=float(dp[1]), dz=float(dp[2]), dr6d=no_rot))
            if not resp.success:
                logger.warning(f"Lift before Reset refused ({resp.error}): resetting from here")
                break
            time.sleep(1.0 / fps)
        time.sleep(LIFT_SETTLE_S)
    req = arm_pb2.ResetRequest()
    if home_joints is not None:
        req.joint_positions.extend(home_joints)
    return arm_stub.Reset(req)


def arm_telemetry(arm_stub, arm_pb2, name, p_cmd, R_cmd):
    """One arm's --dump_obs record: measured pose and joints, and the commanded
    pose (None where there is none: joint mode)."""
    s = arm_stub.GetArmState(arm_pb2.GetArmStateRequest())
    return {
        "arm": name,
        "meas": [s.x, s.y, s.z], "meas_r6d": list(s.r6d), "joints": list(s.joint_positions),
        "cmd": None if p_cmd is None else [float(v) for v in p_cmd],
        "cmd_r6d": (None if R_cmd is None
                    else rotation_matrix_to_rotation_6d_numpy(R_cmd.reshape(1, 3, 3))[0].tolist()),
    }


def compute_relative_state(arm_state, gripper_joints, start_pos, start_rot):
    """Compute 11D relative state: [pos_rel(3), rot_rel_6d(6), gripper(2)]."""
    pos = np.array([arm_state.x, arm_state.y, arm_state.z], dtype=np.float32)
    rot_6d = np.array(list(arm_state.r6d), dtype=np.float32)
    r_current = rotation_6d_to_rotation_matrix_numpy(rot_6d.reshape(1, 6))[0]

    # Pose relative to start, in the START camera frame (gripper-egocentric /
    # frame-independent — MUST match convert_dataset.py):
    #   rel_pos = R_start^T @ (pos - start_pos);  R_rel = R_start^T @ R_current
    rel_pos = start_rot.T @ (pos - start_pos)
    r_relative = start_rot.T @ r_current
    rel_rot_6d = rotation_matrix_to_rotation_6d_numpy(r_relative.reshape(1, 3, 3))[0]

    return np.concatenate([rel_pos, rel_rot_6d, gripper_joints])


def detect_grasp_projection(checkpoint):
    """Was this checkpoint trained on (strategy, closure) instead of raw angles?

    Returns True / False, or None when it cannot be determined.

    Detected from the SAVED NORMALISER RANGES, not from channel names: the
    checkpoint records only feature shapes, so the names are gone by this point
    (`output_features = {"action": {"type": "ACTION", "shape": [11]}}`).

    The discriminator is that both projected channels are normalised to [0, 1]
    whereas raw angles are radians reaching ~1.6. Measured: the projected
    checkpoint has action.max[-2:] = (0.813, 1.000); the raw mustard dataset has
    (1.338, 1.448).

    KNOWN FAILURE MODE, hence the override flag: a raw dataset in which NEITHER
    gripper joint ever exceeded 1 rad (57 deg) in any frame would be misread as
    projected. The decision is logged loudly so it can be caught at a glance.
    """
    if not checkpoint:
        # Remote inference (--policy_addr with no --checkpoint): there is nothing
        # local OR on the Hub to inspect, so auto-detection is impossible. The
        # caller turns None into a hard error demanding --grasp_projection.
        return None
    stats_path = None
    ckpt = _Path(checkpoint)
    if ckpt.is_dir():
        files = sorted(ckpt.glob("*normalizer*.safetensors"))
        stats_path = str(files[0]) if files else None
    else:
        # A Hub id. Fetch JUST the normaliser file (a few KB) rather than giving
        # up: returning None here used to mean "assume raw angles", which sends a
        # closure of 1.0 as 1.0 RADIAN and silently reproduces the under-close —
        # and evaluating a Hub checkpoint is the normal case after a cloud run.
        try:
            from huggingface_hub import list_repo_files, hf_hub_download

            names = [f for f in list_repo_files(checkpoint)
                     if "normalizer" in f and f.endswith(".safetensors")]
            if names:
                stats_path = hf_hub_download(checkpoint, sorted(names)[0])
        except Exception as e:
            logger.warning(f"Could not fetch normaliser stats from the Hub ({e})")
    if stats_path is None:
        return None
    try:
        from safetensors.torch import load_file

        stats = load_file(stats_path)
    except Exception as e:
        logger.warning(f"Could not read normaliser stats ({e}); "
                       "pass --grasp_projection on|off explicitly")
        return None
    amax = stats.get("action.max")
    if amax is None or len(amax) < 2:
        return None
    last_two = [float(v) for v in amax.flatten()[-2:]]
    projected = all(v <= 1.0 + 1e-3 for v in last_two)
    logger.info(f"Grasp projection auto-detect: action.max[-2:] = "
                f"{[round(v, 4) for v in last_two]} -> "
                f"{'PROJECTED (strategy, closure)' if projected else 'RAW angles'}")
    return projected


def resolve_action_space(action_dim, arm_dof, chunk_relative, checkpoint):
    """What do this checkpoint's action numbers MEAN? Returns `joint_mode`.

    The checkpoint does not say, so the width is the evidence - and the width
    alone is not always enough:

        11D                 Cartesian per-step deltas [dp(3), dr6d(6), grip(2)]
        arm_dof + 2         joint space               [arm_q(dof), prox, dist]
        8D                  chunk-relative            [pos(3), rotvec(3), grip(2)]

    Joint-space width follows the ARM: 9 on a 7-DoF OpenArm, 8 on a 6-DoF
    reBot. Chunk-relative is Cartesian and so is 8D on any arm. On a 6-DoF arm
    those collide, and the two readings are not close: six joint angles read as
    chunk-relative become three metres of translation and a rotation vector,
    and the arm is commanded somewhere arbitrary rather than erroring.

    So where 8D is ambiguous this asks the CHECKPOINT - its preprocessor
    records whether a chunk-relative step is registered, which is evidence
    rather than a guess - and where that cannot answer, it refuses. Guessing
    wrong here moves a real arm.
    """
    joint_width = arm_dof + 2

    if action_dim == 11:
        return False
    if action_dim == joint_width and action_dim != 8:
        return True                     # unambiguous joint space (7-DoF arms)

    if action_dim == 8:
        ambiguous = (joint_width == 8)  # a 6-DoF arm: joint space is also 8D
        if not ambiguous:
            if chunk_relative is None:
                raise SystemExit(
                    "This checkpoint emits 8D actions, which is the "
                    "chunk-relative width, but chunk-relative handling is off. "
                    "Running it as per-step deltas would read the rotation's "
                    "last dim as a gripper command. Pass --chunk_relative on.")
            return False

        # 6-DoF arm: 8D is either joint space or chunk-relative.
        if chunk_relative is not None:
            logger.info("8D on a %d-DoF arm is ambiguous; --chunk_relative "
                        "settles it as chunk-relative.", arm_dof)
            return False
        detected = detect_chunk_relative(checkpoint)
        if detected is True:
            logger.info("8D on a %d-DoF arm is ambiguous; the checkpoint's "
                        "preprocessor settles it as chunk-relative.", arm_dof)
            return False
        if detected is False:
            logger.info("8D on a %d-DoF arm is ambiguous; the checkpoint's "
                        "preprocessor registers no chunk-relative step, so "
                        "these are joint-space actions.", arm_dof)
            return True
        raise SystemExit(
            f"This checkpoint emits 8D actions and the arm has {arm_dof} "
            f"joints, so 8D could be EITHER joint space [arm_q({arm_dof}), "
            f"prox, dist] OR chunk-relative [pos(3), rotvec(3), grip(2)]. The "
            f"checkpoint's preprocessor config could not settle it (no local "
            f"checkpoint, or it could not be read). Pass --chunk_relative "
            f"on|off explicitly - reading one as the other commands the arm to "
            f"an arbitrary pose rather than failing.")

    raise SystemExit(
        f"This eval understands 11D Cartesian deltas, {joint_width}D joint "
        f"space for this {arm_dof}-joint arm, or 8D chunk-relative actions. "
        f"This checkpoint emits {action_dim}D.")


def detect_chunk_relative(checkpoint):
    """Was this checkpoint trained with chunk-relative actions?

    Returns True / False, or None when it cannot be determined.

    Unlike detect_grasp_projection() this is exact rather than heuristic: the
    processor config records the registered step NAMES, so the answer is simply
    whether our step is in the preprocessor pipeline.
    """
    if not checkpoint:
        return None  # remote inference with no --checkpoint; caller hard-errors
    cfg = None
    ckpt = _Path(checkpoint)
    if ckpt.is_dir():
        f = ckpt / "policy_preprocessor.json"
        cfg = f if f.is_file() else None
        cfg = str(cfg) if cfg else None
    else:
        try:
            from huggingface_hub import hf_hub_download

            cfg = hf_hub_download(checkpoint, "policy_preprocessor.json")
        except Exception as e:
            logger.warning(f"Could not fetch the processor config from the Hub ({e})")
    if cfg is None:
        return None
    try:
        with open(cfg) as f:
            steps = _json.load(f).get("steps", [])
    except Exception as e:
        logger.warning(f"Could not read the processor config ({e}); "
                       "pass --chunk_relative on|off explicitly")
        return None
    names = [st.get("registry_name") or st.get("class") or "" for st in steps
             if isinstance(st, dict)]
    found = any("chunk_relative" in str(x) for x in names)
    logger.info(f"Chunk-relative auto-detect: preprocessor steps = {names} -> "
                f"{'CHUNK-RELATIVE' if found else 'per-step deltas'}")
    return found


def detect_pose_frame(checkpoint):
    """The pose frame tag of the dataset a LOCAL checkpoint was trained on, or None.

    Checkpoints carry no frame tag of their own; their train_config.json names
    the dataset, whose meta/pose_frame.json (openarm_gripette_simu.pose_frames)
    is the tag. Only local files are read (the dataset's explicit root, else
    the LeRobot cache): no tag found = None, and the caller refuses."""
    from openarm_gripette_simu import pose_frames

    if not checkpoint or not (_Path(checkpoint) / "train_config.json").is_file():
        return None
    try:
        ds = _json.loads((_Path(checkpoint) / "train_config.json").read_text()).get("dataset") or {}
    except Exception as e:  # noqa: BLE001 — an unreadable config is "no tag"
        logger.warning(f"Could not read the checkpoint's train_config.json ({e})")
        return None
    roots = []
    if ds.get("root"):
        roots.append(_Path(ds["root"]))
    if ds.get("repo_id"):
        from lerobot.utils.constants import HF_LEROBOT_HOME

        roots.append(HF_LEROBOT_HOME / ds["repo_id"])
    for root in roots:
        if (root / pose_frames.POSE_FRAME_FILE).is_file():
            frame = pose_frames.dataset_pose_frame(root)
            logger.info(f"Pose frame from the training dataset's tag {root / pose_frames.POSE_FRAME_FILE}: {frame}")
            return frame
    return None


def resolve_pose_frame(flag, checkpoint):
    """--pose_frame, else the training dataset's tag; never guessed (I1, #42).

    Pre-N2 checkpoints (OpenArm sim data recorded about the CAD oak_l, OAK-era
    real data) emit deltas of `cad_oak_l`; since N2 the servers drive P, 17.7 mm
    / 1.57 deg away, so the frame must be known to convert them."""
    tagged = detect_pose_frame(checkpoint)
    if flag is not None:
        if tagged is not None and tagged != flag:
            raise SystemExit(f"--pose_frame {flag} contradicts the training dataset's "
                             f"pose frame tag ({tagged}).")
        return flag
    if tagged is None:
        raise SystemExit(
            "OpenArm: could not determine the policy's pose frame: the checkpoint's training "
            "dataset has no local meta/pose_frame.json tag"
            + (" (remote inference — there is no local checkpoint)" if not checkpoint else "")
            + ".\nPass --pose_frame P (Orbbec-era data and OpenArm sim data recorded "
            "since #42 N2) or --pose_frame cad_oak_l (pre-N2 OpenArm sim data, "
            "OAK-era real data) explicitly. (--pose_frame applies to the OpenArm only.)")
    return tagged


# The OpenArm is the 7-joint arm; its servers drive P. Every other arm (the
# 6-joint reBot) drives its own control frame (oak_l), which is what its data
# and policies are in: --pose_frame does not apply there.
OPENARM_DOF = 7


def pose_frame_for_arm(flag, checkpoint, arm_dof):
    """The pose frame to convert from on this arm, or None for "no conversion".

    OpenArm (arm_dof 7): resolve_pose_frame (flag, else tag, else refuse).
    Any other arm: None, no refusal; `--pose_frame cad_oak_l` is an error there
    (it would conjugate the deltas of a server that already drives oak_l)."""
    if arm_dof == OPENARM_DOF:
        return resolve_pose_frame(flag, checkpoint)
    if flag == "cad_oak_l":
        raise SystemExit(
            f"--pose_frame cad_oak_l applies to the OpenArm only (7 joints); this arm "
            f"reports {arm_dof} joints and its server drives its own control frame, "
            "which is what its policies are in. Drop --pose_frame.")
    return None


class PoseFrameArmStub:
    """The arm stub as a policy of pose frame `frame` expects it (I1, #42).

    The servers drive P. For a policy of another frame X, every Cartesian
    delta is moved to P at the boundary (dC = T_P_X d T_X_P,
    pose_frames.delta_to_current_frame) and every reported pose is moved back
    to X (T_world_X = T_world_P T_P_X): the client drives the same point as
    the pre-N2 evaluate, relative to the Grabette-scene cad_oak_l
    (pose_frames.GRIP_IN_ROOT); the arm model itself moved ~1 mm / 0.38 deg vs
    the pre-N2 model, so old-checkpoint evals differ from the historical runs
    at that level. Everything else passes
    through. A P policy never gets this wrapper (wrap_pose_frame returns the
    stub itself), so the P path is untouched."""

    def __init__(self, stub, arm_pb2, frame):
        self._stub, self._pb2, self._frame = stub, arm_pb2, frame

    def __getattr__(self, name):
        return getattr(self._stub, name)

    def SendCartesianDelta(self, req, *a, **kw):  # noqa: N802 — gRPC method name
        from openarm_gripette_simu import pose_frames
        from openarm_gripette_simu.rotation import delta_6d_to_matrix

        if len(req.dr6d) != 6:  # malformed: let the server reject it with its own message
            return self._stub.SendCartesianDelta(req, *a, **kw)
        d = np.eye(4)
        # The server's own reading of a delta: a degenerate dr6d means "hold".
        d[:3, :3] = delta_6d_to_matrix(np.array(req.dr6d))[0]
        d[:3, 3] = (req.dx, req.dy, req.dz)
        dC = pose_frames.delta_to_current_frame(d, self._frame)
        return self._stub.SendCartesianDelta(self._pb2.CartesianDelta(
            dx=float(dC[0, 3]), dy=float(dC[1, 3]), dz=float(dC[2, 3]),
            dr6d=rotation_matrix_to_rotation_6d_numpy(dC[:3, :3].reshape(1, 3, 3))[0].tolist(),
        ), *a, **kw)

    def GetArmState(self, req, *a, **kw):  # noqa: N802 — gRPC method name
        from openarm_gripette_simu import pose_frames

        s = self._stub.GetArmState(req, *a, **kw)
        T = np.eye(4)
        T[:3, :3] = rotation_6d_to_rotation_matrix_numpy(np.array(s.r6d).reshape(1, 6))[0]
        T[:3, 3] = (s.x, s.y, s.z)
        T = pose_frames.from_current_frame(T, self._frame)
        return self._pb2.ArmState(
            x=float(T[0, 3]), y=float(T[1, 3]), z=float(T[2, 3]),
            r6d=rotation_matrix_to_rotation_6d_numpy(T[:3, :3].reshape(1, 3, 3))[0].tolist(),
            joint_positions=list(s.joint_positions))


def wrap_pose_frame(arm_stub, arm_pb2, frame):
    """The arm stub for a policy of pose frame `frame`: P = the stub itself."""
    from openarm_gripette_simu import pose_frames

    if frame == pose_frames.CURRENT_POSE_FRAME:
        return arm_stub
    logger.info(f"Pose frame {frame}: Cartesian deltas and arm poses converted to/from P "
                "at the arm stub (openarm_gripette_simu.pose_frames)")
    return PoseFrameArmStub(arm_stub, arm_pb2, frame)


def policy_action_queue(policy):
    """The action deque select_action() actually drains, or None.

    Two attributes exist and only one is live: pi05 defines BOTH `_action_queue`
    (drained by select_action) and `_queues[ACTION]` (created in reset() and
    never touched), while ACT/diffusion use `_queues` alone. Reading the dead one
    reports "queue empty" on every tick, so anything keyed on the chunk boundary
    fires continuously.
    """
    q = getattr(policy, "_action_queue", None)
    if q is not None:
        return q
    q = getattr(policy, "_queues", None)
    return q.get("action") if isinstance(q, dict) else None


def act_image_size(policy, key="observation.images.cam0"):
    """(h, w) an ACT checkpoint was trained on, or None for other policies.

    ACT feeds the frame to its backbone as is (no internal resize, unlike
    Diffusion/pi05), so a Gripette stream at another size (648x486 by default)
    shows objects at the wrong scale. Same camera and FOV as the Grabette, so a
    plain rescale restores the training view."""
    config = getattr(policy, "config", None)
    if getattr(config, "type", None) != "act":
        return None
    _c, h, w = config.input_features[key].shape
    return int(h), int(w)


def checkpoint_arms(config):
    """Arm names of a multi-arm checkpoint, in its action order, or None.

    Bimanual Grabette datasets carry one camera per arm,
    `observation.images.<arm>_cam0`, and concatenate one action block per arm
    (convert_dataset.arm_blocks). The action order is what splits the action,
    so it is read from `action_feature_names` (`<arm>_dx` ..., or `<arm>_x` for
    chunk-relative absolute poses) when the config records them; the camera
    order is only the fallback.
    """
    names = [k.removeprefix("observation.images.").removesuffix("_cam0")
             for k in config.input_features
             if k.startswith("observation.images.") and k.endswith("_cam0")]
    if len(names) < 2:
        return None
    order = [n.rsplit("_", 1)[0] for n in getattr(config, "action_feature_names", None) or []
             if n.endswith(("_dx", "_x"))]
    if order and sorted(order) != sorted(names):
        raise SystemExit(f"Checkpoint cameras {names} do not match its action arms {order}.")
    return order or names


def per_arm_addrs(values, arms, flag):
    """One address per arm, in `arms` order. A single-arm policy takes one plain
    HOST:PORT; a multi-arm one takes NAME=HOST:PORT per arm, so an address can
    never be applied to the wrong arm."""
    if arms is None:
        if len(values) != 1:
            raise SystemExit(f"{flag}: one address expected for a single-arm policy, got {values}.")
        return list(values)
    named = dict(v.split("=", 1) for v in values if "=" in v)
    if len(named) != len(values) or sorted(named) != sorted(arms):
        raise SystemExit(
            f"{flag}: this checkpoint drives arms {arms}; pass one NAME=HOST:PORT per arm, e.g. "
            + " ".join(f"{a}=<host>:<port>" for a in arms) + f" (got {values}).")
    return [named[a] for a in arms]


def match_image_size(img, hw):
    """Rescale an HWC frame to hw = (h, w); unchanged if hw is None or already matches."""
    if hw is None or img.shape[:2] == tuple(hw):
        return img
    h, w = hw
    # AREA to shrink (no aliasing), LINEAR to enlarge.
    interp = cv2.INTER_AREA if h < img.shape[0] else cv2.INTER_LINEAR
    return cv2.resize(img, (w, h), interpolation=interp)


def build_observation(
    arm_stub,
    arm_pb2,
    camera,
    use_relative_proprio,
    start_pos,
    start_rot,
    joint_mode=False,
    grasp_projection=None,
):
    """Build the full observation (camera image + state) for one step.

    Returns (camera_image, state, frame_ts_ms)."""
    camera_image, gripper_joints, frame_ts_ms = camera.get()

    if grasp_projection is not None:
        # The policy was TRAINED on (strategy, closure) proprioception, so the
        # live gripper position has to be encoded the same way. Feeding raw
        # angles here would silently put the state channel out of distribution —
        # no error, just a worse policy.
        _s, _c = grasp_projection.encode(float(gripper_joints[0]),
                                         float(gripper_joints[1]))
        gripper_joints = np.array(
            [0.0 if math.isnan(_s) else _s, _c], dtype=np.float32)

    if joint_mode:
        # Joint-space state = [arm_q(7), proximal, distal], matching
        # convert_to_jointspace.py. arm_q from GetArmState; gripper from the
        # gripper service (same 2D as the Cartesian path).
        arm_state = arm_stub.GetArmState(arm_pb2.GetArmStateRequest())
        state = np.concatenate(
            [np.array(arm_state.joint_positions, dtype=np.float32), gripper_joints]
        )
    elif use_relative_proprio:
        arm_state = arm_stub.GetArmState(arm_pb2.GetArmStateRequest())
        state = compute_relative_state(arm_state, gripper_joints, start_pos, start_rot)
    else:
        state = gripper_joints

    return camera_image, state, frame_ts_ms


def run_episode(
    policy,
    preprocessor,
    postprocessor,
    arm_stub,
    gripper_stub,
    arm_pb2,
    gripper_pb2,
    camera,
    device,
    max_steps,
    fps,
    success_check_freq,
    debug,
    use_relative_proprio,
    start_pos,
    start_rot,
    task,
    joint_mode=False,
    clamp_pos_m=None,
    clamp_rot_rad=None,
    translation_gain=1.0,
    max_ticks=1,
    skip_stale=False,
    log_gripper=False,
    log_deltas=False,
    log_latency=False,
    dump_dir=None,
    grip_gain=1.0,
    grip_ref=(0.0, 0.0),
    grip_torque_limit=0.0,
    latch_close=None,
    commit_close=None,
    grip_assist=None,
    assist_log=None,
    grasp_projection=None,
    chunk_relative=None,
    client=None,
    remote_k=None,
    remote_img_wh=None,
    remote_frames=2,
    arms=None,
) -> dict:
    """Run a single evaluation episode. Returns dict with stats.

    chunk_relative: if set, a ChunkRelativeDeltas converting the policy's chunk
    offsets into the body-local deltas SendCartesianDelta expects.

    client: if set, a ficelle PolicyClient replaces local policy inference at
    CHUNK granularity (cartesian sync mode only) — see the remote branch in
    the tick loop below. remote_k/remote_img_wh configure it (see main()).

    arms: for a multi-arm checkpoint, one dict per arm in the checkpoint's arm
    order (name, arm_stub, gripper_stub, camera, grip_ref, grip_assist,
    chunk_relative), replacing the single-arm arguments of the same names. Each
    arm's camera is `observation.images.<name>_cam0`, the states concatenate
    in arm order and the action splits into one block per arm. Cartesian
    deltas, with a 2D gripper state or an 11D relative pose per arm. A relative
    pose uses that arm's own `start_pos` / `start_rot` when the dict carries
    them."""
    if arms is None:
        arms = [{"name": None, "arm_stub": arm_stub, "gripper_stub": gripper_stub,
                 "camera": camera, "grip_ref": grip_ref, "grip_assist": grip_assist,
                 "chunk_relative": chunk_relative}]
    arm_stub, camera = arms[0]["arm_stub"], arms[0]["camera"]
    rels = [arm["chunk_relative"] for arm in arms if arm["chunk_relative"] is not None]
    for arm in arms:
        arm.update(grip_latch=None, prev_ts=None, min_offset=float("inf"),
                   tag=f"{arm['name']:>5} | " if arm["name"] else "")
    n_clamped = 0
    # Remote mode's local action queue (chunk from the last client.infer(),
    # drained one action per tick — mirrors the local policy's own internal
    # action queue, just kept client-side instead of inside `policy`).
    action_queue = []
    # Gripper close-latch (sync path). The gripper is an ABSOLUTE position
    # target re-sent every cycle; successive diffusion draws disagree, so the
    # servo chases a dancing target: visible hesitation, and the deep close
    # commands never persist long enough for the fingers to physically get
    # there (they sit near the time-average of the oscillation). Once any
    # command crosses the threshold, hold the running max — legitimate for
    # end-at-lift datasets where no demo reopens near the object. Per arm
    # (arm["grip_latch"]).
    n_rejected = 0  # arm commands refused by the server (IK-jump watchdog etc.)
    dt = 1.0 / fps
    episode_start = time.perf_counter()
    if dump_dir is not None:
        dump_dir = _Path(dump_dir)
        dump_dir.mkdir(parents=True, exist_ok=True)
        # Commanded pose for state.jsonl: the measured start pose composed with
        # every ACCEPTED delta, the way the server integrates its target. Joint
        # commands have no Cartesian target to compose, so it stays null there.
        for arm in [] if joint_mode else arms:
            s = arm["arm_stub"].GetArmState(arm_pb2.GetArmStateRequest())
            arm["p_cmd"] = np.array([s.x, s.y, s.z])
            arm["R_cmd"] = rotation_6d_to_rotation_matrix_numpy(np.array(s.r6d).reshape(1, 6))[0]
    # Latency bookkeeping. frame_ts is the SERVER's monotonic clock, so an
    # absolute frame→local age is unknowable; instead track (a) inter-frame
    # timestamp deltas = true camera rate + stale-duplicate detection, and
    # (b) staleness = (local_recv − frame_ts) above the episode's minimum
    # offset — how much OLDER than best-case each frame is (buffering/queuing).
    # Per camera (arm["prev_ts"], arm["min_offset"]); with several, the worst one.
    lat_stats = {"dts": [], "stale": 0, "staleness": [], "infer": [], "ticks": []}
    timings = {"obs": [], "infer": [], "arm": [], "grip": [], "tick": []}
    # Wallclock-consistent execution state: t_nominal tracks how much demo
    # time has been sent to the arm; each iteration covers the elapsed real
    # time, capped at max_ticks. CAUTION — the cap only helps when the loop
    # is USUALLY at 50 Hz with occasional hiccups: each tick costs ~20 ms
    # (one send incl. server-side IK + amortized inference), so if the loop
    # can't hold rate the compensation saturates at the cap and delivers
    # violent multi-tick motion bursts instead of catching up. max_ticks=1
    # disables it: smooth motion at whatever fraction of demo speed the
    # loop achieves.
    t_nominal = None
    # Loop-period history for --skip_stale: converts the measured frame
    # staleness (wall ms) into "how many chunk actions the arm has already
    # executed since this observation was captured".
    prev_loop_start = None
    loop_periods = []
    # Local ACT only: frames are rescaled to the training size before inference.
    for arm in arms:
        arm["image_key"] = (f"observation.images.{arm['name']}_cam0" if arm["name"]
                            else "observation.images.cam0")
        arm["image_hw"] = act_image_size(policy, arm["image_key"])
        if arm["image_hw"] is not None:
            logger.info(f"ACT: {arm['image_key']} rescaled to the training size "
                        f"{arm['image_hw'][1]}x{arm['image_hw'][0]}")

    for step in range(max_steps):
        loop_start = time.perf_counter()
        if prev_loop_start is not None:
            loop_periods.append(loop_start - prev_loop_start)
        prev_loop_start = loop_start
        t_arm = t_grip = 0.0

        # --- Observe ---
        images, states = [], []
        recv_ms = time.perf_counter() * 1000.0
        stalenesses, all_dts = [], []
        for arm in arms:
            img, st, frame_ts_ms = build_observation(
                arm["arm_stub"],
                arm_pb2,
                arm["camera"],
                use_relative_proprio,
                arm.get("start_pos", start_pos),
                arm.get("start_rot", start_rot),
                joint_mode=joint_mode,
                grasp_projection=grasp_projection,
            )
            images.append(img)
            states.append(st)
            arm["state"] = st
            recv_ms = time.perf_counter() * 1000.0
            arm["min_offset"] = min(arm["min_offset"], recv_ms - frame_ts_ms)
            stalenesses.append((recv_ms - frame_ts_ms) - arm["min_offset"])
            if arm["prev_ts"] is not None:
                all_dts.append(frame_ts_ms - arm["prev_ts"])
            arm["prev_ts"] = frame_ts_ms
        camera_image = images[0]
        state = np.concatenate(states).astype(np.float32)
        frame_staleness = max(stalenesses)
        frame_dts = min(all_dts) if all_dts else None
        t_obs_done = time.perf_counter()

        # Dump the exact observation fed to the policy (pre-normalization), for
        # offline train/deploy distribution checks (DiffusionPolicy/ood_check.py).
        # camera_image is RGB HWC uint8 here; cv2.imwrite expects BGR.
        if dump_dir is not None:
            # Lowest PNG compression: default (3) costs tens of ms per full-res
            # frame, a large fraction of the 20 ms loop budget. Still lossless.
            for arm, img in zip(arms, images):
                suffix = f"_{arm['name']}" if arm["name"] else ""
                cv2.imwrite(str(dump_dir / f"obs_{step:05d}{suffix}.png"),
                            cv2.cvtColor(img, cv2.COLOR_RGB2BGR),
                            [cv2.IMWRITE_PNG_COMPRESSION, 1])
            with open(dump_dir / "state.jsonl", "a") as f:
                f.write(_json.dumps({
                    "step": step, "t": time.perf_counter() - episode_start,
                    "state": [float(v) for v in state],
                    "arms": [arm_telemetry(arm["arm_stub"], arm_pb2, arm["name"],
                                           arm.get("p_cmd"), arm.get("R_cmd")) for arm in arms],
                }) + "\n")

        if client is None:
            batch = {
                "observation.state": torch.from_numpy(state).float().unsqueeze(0).to(device),
                # VLA policies (Pi0/Pi0Fast/Pi0.5) require a language task string;
                # their preprocessor tokenizes it into the prompt. Classic policies
                # (Diffusion/ACT) ignore it — exactly as during training, where the
                # dataset always carried a `task` field. Harmless to always include.
                "task": task,
            }
            for arm, img in zip(arms, images):
                image_tensor = torch.from_numpy(match_image_size(img, arm["image_hw"])).float() / 255.0
                batch[arm["image_key"]] = image_tensor.permute(2, 0, 1).contiguous().unsqueeze(0).to(device)

        # --- Inference + wallclock-consistent execution ---
        # The training data is 50 fps: one action = the motion of ONE 20 ms
        # tick. If the loop can't hold 50 Hz (camera acquisition, inference),
        # sending one delta per iteration executes the demo in slow motion
        # with target hops (the measured 5 Hz jerky-and-10x-slow failure).
        # Instead, consume as many chunk actions as WALL-CLOCK ticks elapsed
        # since the last iteration and send each as its own command (a replay
        # burst) — motion runs at demonstrated speed whatever the loop rate.
        t_inf = time.perf_counter()
        if client is None:
            batch = preprocessor(batch)

        if joint_mode:
            with torch.no_grad():
                action = policy.select_action(batch)
            action = postprocessor(action)
            infer_ms = (time.perf_counter() - t_inf) * 1000.0
            action_np = action.squeeze(0).cpu().numpy()
            # 9D joint action: [arm_q(7), proximal, distal] — absolute, no
            # composition needed; slow loops just track a slower reference.
            arm_joints = action_np[:7]
            arms[0]["goal"] = action_np[7:9]
            t0 = time.perf_counter()
            arm_stub.SendJointCommand(arm_pb2.JointCommand(joint_positions=arm_joints.tolist()))
            t_arm += time.perf_counter() - t0
            n_ticks = 1
        else:
            now = time.perf_counter()
            if t_nominal is None:
                t_nominal = now
            n_ticks = int(np.clip(round((now - t_nominal) / dt), 1, max_ticks))
            t_nominal += n_ticks * dt
            if abs(now - t_nominal) > 0.5:  # lost sync (pause/debugger) → resync
                t_nominal = now

            # Send each tick's delta as its OWN command, exactly like a
            # training-rate replay burst. The arm integrator accumulates them
            # identically to one composed delta, but each command stays small
            # (one tick + client clamps), which is what the server's IK-jump
            # watchdog is calibrated for: a single COMPOUND delta of n_ticks
            # motion looks like a singularity branch flip (>15deg on one joint
            # in one command) and latches the arm frozen. p_acc/R_acc compose
            # the ACCEPTED deltas for logging only.
            for arm in arms:
                arm.update(p_acc=np.zeros(3), R_acc=np.eye(3), goal=None)
            frozen_error = None
            for _ in range(n_ticks):
                # Latency compensation (UMI-style): when the policy is about
                # to REPLAN (action queue empty), the new chunk starts from
                # the pose in the observation — but that frame is stale, and
                # the arm has kept executing while it aged. The chunk's first
                # k actions describe motion the arm has ALREADY done; executing
                # them again overshoots (the "push through the object" failure).
                # Discard them: k = staleness / measured loop period.
                if client is None and skip_stale and loop_periods:
                    q = policy_action_queue(policy)
                    if q is not None and len(q) == 0:
                        period_ms = 1000.0 * float(np.median(loop_periods[-20:]))
                        k = int(np.clip(round(frame_staleness / max(period_ms, 1.0)),
                                        0, policy.config.n_action_steps - 1))
                        if k:
                            # The drops land inside the NEW chunk, so the
                            # reference resets here rather than at the main
                            # select_action below (whose queue is no longer
                            # empty by then).
                            for rel in rels:
                                rel.reset()
                        for _ in range(k):
                            with torch.no_grad():
                                a_drop = policy.select_action(batch)  # discard stale head
                            if rels:
                                # Motion the arm has already made. Advance the
                                # converter's cursor over it so the next command
                                # is measured from the last SKIPPED action — feed
                                # it nothing and the first delta replays the whole
                                # dropped head.
                                a_drop = postprocessor(a_drop).squeeze(0).cpu().numpy()
                                for rel, a_arm in zip(rels, np.split(a_drop, len(arms))):
                                    rel.step(a_arm)
                        if log_latency and k:
                            print(f"  skip_stale: dropped {k} chunk-head action(s) "
                                  f"(staleness {frame_staleness:.0f}ms / period {period_ms:.0f}ms)",
                                  flush=True)
                if client is not None:
                    # Remote CHUNK-granularity inference: refill the local
                    # action queue with one ficelle round trip when it runs
                    # dry, then pop one action per tick — the wire-protocol
                    # equivalent of the local policy's own internal action
                    # queue (policy.select_action, below).
                    if not action_queue:
                        # This path builds its own observation instead of going
                        # through build_observation(), so the projection has to be
                        # applied HERE too. Sending raw angles to a policy trained
                        # on (strategy, closure) is silent — no error, just a state
                        # channel out of distribution.
                        def _state(g):
                            if grasp_projection is None:
                                return g
                            s_, c_ = grasp_projection.encode(float(g[0]), float(g[1]))
                            return [0.0 if math.isnan(s_) else s_, c_]

                        def _img(img):
                            return cv2.resize(img, remote_img_wh, interpolation=cv2.INTER_AREA)

                        # One camera per arm under its own key; the gripper
                        # states concatenate in arm order (one arm: cam0, 2D).
                        obs = {"task": task}
                        if remote_frames == 2:
                            pairs = [arm["camera"].get_pair() for arm in arms]
                            for arm, ((img_prev, _, _), (img_now, _, _)) in zip(arms, pairs):
                                obs[arm["image_key"]] = np.stack([_img(img_prev), _img(img_now)])
                            obs["observation.state"] = np.stack(
                                [np.concatenate([_state(p[k][1]) for p in pairs]) for k in (0, 1)]
                            ).astype(np.float32)
                        else:
                            # Single-frame policies (Pi0/Pi0.5): freshest frame
                            # at replan time, unstacked wire shapes.
                            frames = [arm["camera"].get() for arm in arms]
                            for arm, (img_now, _, _) in zip(arms, frames):
                                obs[arm["image_key"]] = _img(img_now)
                            obs["observation.state"] = np.concatenate(
                                [_state(g) for _, g, _ in frames]).astype(np.float32)
                        reply = client.infer(obs)
                        action_queue.extend(list(reply["actions"][:remote_k]))
                        for rel in rels:
                            rel.reset()  # a fresh chunk, a fresh reference
                    a_np = action_queue.pop(0)
                else:
                    if rels:
                        q = policy_action_queue(policy)
                        if q is not None and len(q) == 0:
                            # About to replan: the next action opens a new chunk,
                            # measured from a new reference pose.
                            for rel in rels:
                                rel.reset()
                    if commit_close is not None:
                        q = policy_action_queue(policy)
                        if q is not None and len(q) == 0:
                            # Close-commit (see run_episode_async): fill the queue
                            # ourselves, with the WHOLE chunk when its gripper
                            # crosses the threshold within the n_action_steps we
                            # would execute anyway, so the next replan comes after
                            # the close instead of cancelling it. Unlike async,
                            # only that head counts: ACT always plans a close in
                            # its chunk's tail, so a whole-chunk trigger fired on
                            # the very first chunk (real arm, 2026-11-24) and
                            # closed blind from the start image.
                            with torch.no_grad():
                                full = policy.predict_action_chunk(batch)
                            n_exec = min(policy.config.n_action_steps, full.shape[1])
                            commit = any(
                                float(postprocessor(full[:, i]).squeeze(0).cpu().numpy()
                                      .reshape(len(arms), -1)[:, -2:].max())
                                > commit_close for i in range(n_exec))
                            keep = full.shape[1] if commit else n_exec
                            # A new deque: lerobot caps the queue at n_action_steps.
                            policy._action_queue = deque(full[:, :keep].transpose(0, 1))
                            if commit:
                                print(f"CLOSE COMMIT at step {step}: chunk crosses "
                                      f"{commit_close:.2f}, executing all {keep} actions",
                                      flush=True)
                    with torch.no_grad():
                        a = policy.select_action(batch)
                    a = postprocessor(a)
                    a_np = a.squeeze(0).cpu().numpy()
                for arm, a_arm in zip(arms, np.split(a_np, len(arms))):
                    if arm["chunk_relative"] is not None:
                        # Offsets-from-reference -> body-local deltas. The chunk's
                        # reference pose cancels in the difference, which is why the
                        # arm never needs to be told what it was.
                        dp, dr6, arm["goal"] = arm["chunk_relative"].step(a_arm)
                    else:
                        dp, dr6, arm["goal"] = a_arm[:3], a_arm[3:9], a_arm[9:]
                    dp = dp * translation_gain
                    if clamp_pos_m is not None or clamp_rot_rad is not None:
                        dp, dr6, was = clamp_delta(dp, dr6, clamp_pos_m, clamp_rot_rad)
                        n_clamped += int(was)
                    t0 = time.perf_counter()
                    resp = arm["arm_stub"].SendCartesianDelta(
                        arm_pb2.CartesianDelta(
                            dx=float(dp[0]), dy=float(dp[1]), dz=float(dp[2]),
                            dr6d=dr6.tolist(),
                        )
                    )
                    t_arm += time.perf_counter() - t0
                    if not resp.success:
                        # The real-arm server rejects unsafe commands (IK-jump
                        # watchdog) and, once latched, freezes ALL motion until
                        # Reset. Silently dropping these responses means running
                        # the policy against a frozen arm — surface them loudly.
                        n_rejected += 1
                        if "frozen" in resp.error:
                            frozen_error = f"{arm['tag']}{resp.error}"
                            break
                        if n_rejected <= 5 or n_rejected % 25 == 0:
                            print(f"ARM REJECTED delta #{n_rejected}: {arm['tag']}{resp.error}",
                                  flush=True)
                        continue  # rejected delta was NOT applied: skip composition
                    R_i = rotation_6d_to_rotation_matrix_numpy(dr6.reshape(1, 6))[0]
                    arm["p_acc"] = arm["p_acc"] + arm["R_acc"] @ dp
                    arm["R_acc"] = arm["R_acc"] @ R_i
                    if "p_cmd" in arm:
                        arm["p_cmd"] = arm["p_cmd"] + arm["R_cmd"] @ dp
                        arm["R_cmd"] = arm["R_cmd"] @ R_i
                if frozen_error is not None:
                    break
            infer_ms = (time.perf_counter() - t_inf - t_arm) * 1000.0

            if frozen_error is not None:
                print(
                    f"\nARM MOTION FROZEN at step {step}: {frozen_error}\n"
                    f"The server's IK-jump watchdog latched (check the arm "
                    f"server log for the tripping joint). Aborting episode — "
                    f"Reset/re-home the arm before the next one.",
                    flush=True,
                )
                return {
                    "success": False,
                    "steps": step + 1,
                    "displacement_mm": 0.0,
                    "duration_s": time.perf_counter() - episode_start,
                    "n_clamped": n_clamped,
                    "n_rejected": n_rejected,
                }

        for arm in arms:
            gripper_goal, state, tag = arm["goal"], arm["state"], arm["tag"]
            grip_assist, cam = arm["grip_assist"], arm["camera"]
            gg1 = float(gripper_goal[0])
            gg2 = float(gripper_goal[1]) if len(gripper_goal) > 1 else 0.0
            if grasp_projection is not None:
                # The policy's last two outputs are (strategy, closure), not angles.
                # Decode to angles HERE, before latch/gain/assist, so everything
                # downstream keeps operating on angles exactly as it always has.
                #
                # closure = 1 means "drive fully closed along this strategy" — the
                # object stops the fingers at the torque cap. That is the whole point:
                # the policy no longer has to predict an object-dependent angle.
                _sc = (gg1, gg2)
                gg1, gg2 = grasp_projection.decode(gg1, gg2)
                gg1, gg2, _clamped = clamp_to_command_limits(gg1, gg2)
                if step == 0 or _sc[1] >= 0.999:
                    print(f"proj step {step:3d} | {tag}s={_sc[0]:.3f} c={_sc[1]:.3f} -> "
                          f"prox={math.degrees(gg1):.1f}° dist={math.degrees(gg2):.1f}°"
                          f"{' CLAMPED' if _clamped else ''}", flush=True)
            if grip_assist is not None:
                # Minimal intervention: the assist only acts once the policy has
                # settled closed WITHOUT load (see GripAssist). Outside that state
                # the policy's gripper command passes through untouched, so the
                # approach and any already-good grasp are never perturbed.
                _load = cam.get_load()
                _model_grip = (gg1, gg2)
                gg1, gg2 = grip_assist.update((gg1, gg2), _load, step,
                                              meas=tuple(state[-2:]))
                if assist_log is not None:
                    # Structured per-tick trace: everything needed to reconstruct a
                    # grasp attempt offline (why it engaged or didn't, what it sent,
                    # what the fingers and the load actually did).
                    # Re-opened in append mode per tick ON PURPOSE: each line is
                    # flushed and closed immediately, so the trace survives the run
                    # being killed — which is how these runs usually end. The cost
                    # (tens of microseconds) is noise next to the loop's gRPC round
                    # trips, and this is opt-in debug output.
                    with open(assist_log, "a") as f:
                        f.write(_json.dumps({
                            "step": step, "t": time.perf_counter() - episode_start,
                            **({"arm": arm["name"]} if arm["name"] else {}),
                            "model_grip": [round(float(v), 4) for v in _model_grip],
                            "sent_grip": [round(float(gg1), 4), round(float(gg2), 4)],
                            "obs_grip": [round(float(v), 4) for v in state[-2:]],
                            "load": [round(float(v), 1) for v in _load],
                            "state": grip_assist.state,
                            "offset": round(grip_assist.offset, 4),
                            "lag": round(float(grip_assist.lag), 5),
                            "advance": round(float(grip_assist.advance), 5),
                            "why": grip_assist.why,
                        }) + "\n")
            else:
                if latch_close is not None:
                    if arm["grip_latch"] is None and max(gg1, gg2) > latch_close:
                        arm["grip_latch"] = [gg1, gg2]
                        print(f"CLOSE LATCHED at step {step}{' (' + arm['name'] + ')' if arm['name'] else ''}",
                              flush=True)
                    if arm["grip_latch"] is not None:
                        arm["grip_latch"] = [max(arm["grip_latch"][0], gg1),
                                             max(arm["grip_latch"][1], gg2)]
                        gg1, gg2 = arm["grip_latch"]
                gg1, gg2 = apply_grip_gain(gg1, gg2, grip_gain, arm["grip_ref"])
            t0 = time.perf_counter()
            # Do not block: a WiFi round trip to the Pi overran the tick.
            # Do not drop the future either — see _send_gripper.
            _send_gripper(
                arm["gripper_stub"],
                gripper_pb2.MotorCommand(
                    motor1_goal=gg1, motor2_goal=gg2,
                    motor1_torque_limit=grip_torque_limit,
                    motor2_torque_limit=grip_torque_limit,
                ),
            )
            t_grip += time.perf_counter() - t0

            if log_deltas and not joint_mode:
                # The net motion commanded this iteration (post-clamp): the
                # composition of the ACCEPTED per-tick deltas, plus gripper goals.
                ang_deg = np.degrees(np.arccos(np.clip((np.trace(arm["R_acc"]) - 1.0) / 2.0, -1.0, 1.0)))
                d_mm = arm["p_acc"] * 1000.0
                print(
                    f"step {step:3d} | {tag}Δpos mm: [{d_mm[0]:+6.2f} {d_mm[1]:+6.2f} {d_mm[2]:+6.2f}]"
                    f" |Δ| {np.linalg.norm(d_mm):5.2f} | Δrot {ang_deg:5.2f}° | x{n_ticks} tick(s)"
                    f" | grip ({gripper_goal[0]:+.3f}, "
                    f"{gripper_goal[1] if len(gripper_goal) > 1 else 0.0:+.3f})",
                    flush=True,
                )

            if log_gripper:
                # state[-2:] is always the observed gripper (2D-only, relative, and
                # joint-space states all end with [proximal, distal]).
                obs_g = state[-2:]
                obs_dist = obs_g[1] if len(obs_g) > 1 else 0.0
                model_dist = gripper_goal[1] if len(gripper_goal) > 1 else 0.0
                load1, load2 = cam.get_load()
                # `cmd` is what was actually SENT (gg1,gg2 — post commit/latch/gain
                # override); the model's raw goal follows in parens so an assist
                # override is visible (cmd pinned while the model's own goal drifts).
                assist_tag = ""
                if grip_assist is not None:
                    assist_tag = (f" | {grip_assist.state}+{grip_assist.offset:.3f}"
                                  f" lag={grip_assist.lag:.4f} adv={grip_assist.advance:.4f}"
                                  f" [{grip_assist.why}]")
                # With the projection active, state[-2:] and the model's own output are
                # (strategy, closure), NOT angles — labelling them prox/dist made a
                # firm 60 deg grasp read as "prox=+0.02", which is badly misleading.
                # Print the pair under its real names and the angles it means.
                if grasp_projection is not None:
                    _op, _od = grasp_projection.decode(float(obs_g[0]), float(obs_dist))
                    obs_txt = (f" | obs: s={obs_g[0]:+.4f} c={obs_dist:+.4f}"
                               f" (= prox {math.degrees(_op):5.1f}° dist {math.degrees(_od):5.1f}°)")
                    model_txt = f" (model s={gripper_goal[0]:+.3f} c={model_dist:+.3f})"
                else:
                    obs_txt = f" | obs: prox={obs_g[0]:+.4f} dist={obs_dist:+.4f}"
                    model_txt = f" (model {gripper_goal[0]:+.3f}/{model_dist:+.3f})"
                print(
                    f"step {step:3d} | {tag}gripper cmd: prox={gg1:+.4f} dist={gg2:+.4f}"
                    f"{model_txt}"
                    f"{assist_tag}"
                    f"{obs_txt}"
                    f" | load: prox={load1:+.0f} dist={load2:+.0f}",
                    flush=True,
                )

        if log_latency:
            lat_stats["infer"].append(infer_ms)
            lat_stats["staleness"].append(frame_staleness)
            lat_stats["ticks"].append(n_ticks)
            if frame_dts is not None:
                lat_stats["dts"].append(frame_dts)
                if frame_dts <= 0.0:
                    lat_stats["stale"] += 1
            tick = {"obs": t_obs_done - loop_start, "infer": infer_ms / 1000.0, "arm": t_arm,
                    "grip": t_grip, "tick": time.perf_counter() - loop_start}
            for k, v in tick.items():
                timings[k].append(v * 1000.0)
            print(
                f"lat step {step:3d} | frame Δts {frame_dts if frame_dts is not None else 0.0:6.1f}ms"
                f"{' STALE' if frame_dts is not None and frame_dts <= 0 else ''}"
                f" | staleness +{frame_staleness:5.1f}ms | obs {timings['obs'][-1]:5.1f}"
                f" | infer {infer_ms:5.1f} | arms {timings['arm'][-1]:5.1f}"
                f" | grippers {timings['grip'][-1]:5.1f} | tick {timings['tick'][-1]:5.1f}ms"
                f" | ticks x{n_ticks}{'  OVERRUN' if tick['tick'] > dt else ''}",
                flush=True,
            )

        # --- Debug display ---
        if debug:
            img_display = np.hstack([match_image_size(img, camera_image.shape[:2]) for img in images])
            label = (f"Step {step} | joint cmd" if joint_mode
                     else f"Step {step} | delta {np.linalg.norm(arms[0]['p_acc']) * 1000:.1f}mm")
            cv2.putText(
                img_display,
                label,
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
            )
            debug_display(cv2.cvtColor(img_display, cv2.COLOR_RGB2BGR))

        # --- Check success ---
        if step > 0 and step % success_check_freq == 0:
            status = arm_stub.GetSuccessStatus(arm_pb2.SuccessStatusRequest())
            if status.goal_reached:
                return {
                    "success": True,
                    "steps": step + 1,
                    "displacement_mm": status.cube_displacement * 1000,
                    "duration_s": time.perf_counter() - episode_start,
                    "n_clamped": n_clamped,
                    "n_rejected": n_rejected,
                }

        # --- Timing ---
        elapsed = time.perf_counter() - loop_start
        if (remaining := dt - elapsed) > 0:
            time.sleep(remaining)

    # Episode ended without success
    status = arm_stub.GetSuccessStatus(arm_pb2.SuccessStatusRequest())
    if log_latency and lat_stats["infer"]:
        dts = np.array(lat_stats["dts"]) if lat_stats["dts"] else np.array([0.0])
        st = np.array(lat_stats["staleness"])
        inf = np.array(lat_stats["infer"])
        tk = np.array(lat_stats["ticks"])
        n = len(inf)
        print(
            f"LATENCY SUMMARY ({n} steps) | camera: median Δts {np.median(dts):.1f}ms "
            f"(≈{1000.0 / max(np.median(dts), 1e-6):.0f}Hz), stale frames {lat_stats['stale']}/{n} "
            f"({100.0 * lat_stats['stale'] / n:.0f}%) | staleness p50 {np.percentile(st, 50):.0f}ms "
            f"p95 {np.percentile(st, 95):.0f}ms | infer p50 {np.percentile(inf, 50):.0f}ms "
            f"p95 {np.percentile(inf, 95):.0f}ms | ticks/send p50 {np.percentile(tk, 50):.0f} "
            f"(1 = loop holds {1.0 / dt:.0f}Hz; >1 = wallclock compensation active) | "
            f"loop target {dt * 1000:.0f}ms",
            flush=True,
        )
        print(f"Timings over {n} steps (ms; arms/grippers summed over {len(arms)} arm(s)):",
              flush=True)
        for k, v in timings.items():
            v = np.asarray(v)
            print(f"  {k:6s} median {np.median(v):6.1f}  p90 {np.percentile(v, 90):6.1f}  "
                  f"max {v.max():6.1f}", flush=True)
        n_over = int(np.sum(np.asarray(timings["tick"]) > dt * 1000.0))
        print(f"  {n_over} of {n} ticks over the {dt * 1000:.1f} ms budget; loop ran at "
              f"{n / (time.perf_counter() - episode_start):.1f} Hz (target {fps:g})", flush=True)

    if n_rejected > 0:
        print(
            f"WARNING: the arm server rejected {n_rejected} command(s) this "
            f"episode — the executed motion differs from what the policy "
            f"commanded. See the 'ARM REJECTED' lines above for the reason "
            f"per command (IK-jump watchdog, contact/target-lead cap, ...); "
            f"they are different faults with different fixes.",
            flush=True,
        )
    return {
        "success": status.goal_reached,
        "steps": max_steps,
        "displacement_mm": status.cube_displacement * 1000,
        "duration_s": time.perf_counter() - episode_start,
        "n_clamped": n_clamped,
        "n_rejected": n_rejected,
    }


def run_episode_async(
    policy,
    preprocessor,
    postprocessor,
    arm_stub,
    gripper_stub,
    arm_pb2,
    gripper_pb2,
    camera,
    device,
    max_steps,
    fps,
    success_check_freq,
    task,
    clamp_pos_m=None,
    clamp_rot_rad=None,
    translation_gain=1.0,
    latch_close=None,
    commit_close=None,
    log_deltas=False,
    log_latency=False,
    dump_dir=None,
    grip_gain=1.0,
    grip_ref=(0.0, 0.0),
    grip_torque_limit=0.0,
) -> dict:
    """Async episode: ChunkExecutor streams actions at exactly `fps` (the demo
    clock) while this loop replans as fast as inference allows (~10 Hz), each
    time from the freshest camera pair. This reproduces the training/sim
    dynamics: demo-speed motion, ~20 ms-scale feedback, no pauses.

    Observation pairs: the policy is n_obs_steps=2 — it conditions on
    inter-frame MOTION. Each replan feeds the two most recent distinct camera
    frames (the camera period, ~50 ms, is the closest physics allows to the
    20 ms training spacing) instead of whatever two frames consecutive loop
    iterations happened to see. Chunk handoff skips the actions already
    executed since the newest frame was captured (executor tick count + frame
    staleness), so the new chunk continues from the arm's true pose.

    Supports the gripper-only (2D state) cartesian models only.
    """
    n_act = int(policy.config.n_action_steps)
    if not isinstance(getattr(policy, "_queues", None), dict) or "action" not in policy._queues:
        raise SystemExit("--async_exec needs the lerobot queue-based policy API "
                         "(Diffusion); this policy type doesn't expose _queues['action'].")
    if dump_dir is not None:
        dump_dir = _Path(dump_dir)
        dump_dir.mkdir(parents=True, exist_ok=True)

    def make_batch(img, grip):
        state = torch.from_numpy(np.asarray(grip, dtype=np.float32))
        im = torch.from_numpy(img).float().div_(255.0).permute(2, 0, 1).contiguous()
        return {
            "observation.state": state.unsqueeze(0).to(device),
            "observation.images.cam0": im.unsqueeze(0).to(device),
            "task": task,
        }

    ep_start_pos, ep_start_rot = capture_start_pose(arm_stub, arm_pb2)
    executor = ChunkExecutor(arm_stub, arm_pb2, gripper_stub, gripper_pb2, fps,
                             clamp_pos_m=clamp_pos_m, clamp_rot_rad=clamp_rot_rad,
                             translation_gain=translation_gain,
                             start_pos=ep_start_pos.astype(np.float64),
                             start_rot=ep_start_rot.astype(np.float64),
                             latch_close=latch_close,
                             grip_gain=grip_gain, grip_ref=grip_ref,
                             grip_torque_limit=grip_torque_limit)
    episode_start = time.perf_counter()
    lat_min_offset = float("inf")
    stats = {"infer": [], "skip": [], "chunk": []}
    cycle = 0
    first_cycle = True
    success = False
    n_commits = 0
    first_commit_tick = None
    try:
        while executor.sent_count < max_steps and executor.frozen is None:
            (img_prev, grip_prev, _ts_prev), (img_now, grip_now, ts_now) = camera.get_pair()
            sent_at_obs = executor.sent_count
            recv_ms = time.perf_counter() * 1000.0
            lat_min_offset = min(lat_min_offset, recv_ms - ts_now)
            staleness_ms = (recv_ms - ts_now) - lat_min_offset

            t_inf = time.perf_counter()
            with torch.no_grad():
                # First call feeds obs[t-1] and pops the leftover action we
                # deliberately keep in the queue (see drain below), so it does
                # NOT trigger generation. Second call feeds obs[t]: queue now
                # empty -> generates the chunk conditioned on the (t-1, t)
                # camera pair, matching training's consecutive-frame stacking.
                _ = policy.select_action(preprocessor(make_batch(img_prev, grip_prev)))
                if first_cycle:
                    # No leftover existed: that call generated a junk chunk
                    # from a duplicated frame. Flush it so the next call
                    # regenerates from the real pair.
                    policy._queues["action"].clear()
                    first_cycle = False
                a0 = policy.select_action(preprocessor(make_batch(img_now, grip_now)))
            actions = [postprocessor(a0)]
            q = policy._queues["action"]
            while len(q) > 1:  # leave exactly one for the next cycle's prev-feed
                actions.append(postprocessor(q.popleft()))
            infer_ms = (time.perf_counter() - t_inf) * 1000.0
            chunk = [a.squeeze(0).cpu().numpy() for a in actions]

            # Skip = ticks executed while this obs aged: sends since the frame
            # was grabbed + the frame's own staleness converted to ticks.
            skip = (executor.sent_count - sent_at_obs) + int(round(staleness_ms * fps / 1000.0))
            k = executor.submit(chunk, skip)

            # Close-commit: the model initiates a close almost only by
            # CONTINUING one it observes (finger motion / raised grip state) —
            # measured P(initiate|static pre-grasp) ~ 0-15% vs 100% once the
            # state shows a started close. Replanning every ~3 ticks re-rolls
            # that dice and executes only chunk heads, so the close stays
            # forever in the receding tail. When a drawn chunk crosses the
            # threshold, execute it TO THE END without replanning: the fingers
            # actually move, the state rises, and the next replan continues
            # the close instead of re-deciding it.
            # Trigger on a crossing ANYWHERE in the chunk. A head-only window
            # (tried: first 8 actions) sounds cleaner — "commit only when the
            # close is imminent" — but it silently re-creates the
            # never-ignites failure for models that schedule their close
            # further ahead than the window (measured: the mustard-200 model
            # kept its close 9-13 steps out through 40+ replans; the commit
            # never armed and the arm pressed into the workspace boundary).
            # The cost of the full-chunk trigger is an occasional early
            # commit that closes while still advancing (a push, sometimes a
            # miss); the cost of the window is never grasping at all.
            if commit_close is not None and any(
                float(max(a[9], a[10] if a.shape[0] > 10 else 0.0)) > commit_close
                for a in chunk[k:]
            ):
                if n_commits == 0:
                    first_commit_tick = executor.sent_count
                n_commits += 1
                print(f"CLOSE COMMIT at tick {executor.sent_count}: chunk crosses "
                      f"{commit_close:.2f}, executing to the end without replan", flush=True)
                while (executor.remaining() > 0 and executor.frozen is None
                       and executor.sent_count < max_steps):
                    time.sleep(0.005)

            stats["infer"].append(infer_ms)
            stats["skip"].append(k)
            stats["chunk"].append(len(chunk) - k)
            if log_deltas or log_latency:
                d0 = chunk[min(k, len(chunk) - 1)]
                print(
                    f"cycle {cycle:3d} | tick {executor.sent_count:4d} | "
                    f"infer {infer_ms:5.1f}ms | chunk {len(chunk)} skip {k} | "
                    f"staleness +{staleness_ms:4.0f}ms | underruns {executor.underruns} | "
                    f"Δ0 [{d0[0] * 1000:+5.1f} {d0[1] * 1000:+5.1f} {d0[2] * 1000:+5.1f}]mm "
                    f"grip ({d0[9]:+.3f}, {d0[10] if len(d0) > 10 else 0.0:+.3f})",
                    flush=True,
                )
            if dump_dir is not None:
                cv2.imwrite(str(dump_dir / f"obs_{executor.sent_count:05d}.png"),
                            cv2.cvtColor(img_now, cv2.COLOR_RGB2BGR),
                            [cv2.IMWRITE_PNG_COMPRESSION, 1])
                # Trajectory telemetry: measured FK vs integrated commanded
                # pose — the "real numbers" for speed/overshoot/tracking
                # analysis (DiffusionPolicy/compare_traj.py).
                telemetry = arm_telemetry(arm_stub, arm_pb2, None, *executor.cmd_pose())
                telemetry["grip_cmd"] = [float(chunk[-1][9]),
                                         float(chunk[-1][10]) if chunk[-1].shape[0] > 10 else 0.0]
                with open(dump_dir / "state.jsonl", "a") as f:
                    f.write(_json.dumps({
                        "step": int(executor.sent_count), "t": time.perf_counter() - episode_start,
                        "state": [float(v) for v in grip_now], "arms": [telemetry],
                    }) + "\n")

            if cycle % max(success_check_freq // n_act, 1) == 0:
                status = arm_stub.GetSuccessStatus(arm_pb2.SuccessStatusRequest())
                if status.goal_reached:
                    success = True
                    break
            cycle += 1
    finally:
        executor.stop()

    if executor.frozen is not None:
        print(f"\nARM MOTION FROZEN: {executor.frozen}\nReset/re-home before the next episode.",
              flush=True)
    status = arm_stub.GetSuccessStatus(arm_pb2.SuccessStatusRequest())
    success = success or status.goal_reached
    if log_latency and stats["infer"]:
        inf = np.array(stats["infer"])
        sk = np.array(stats["skip"])
        total = executor.sent_count + executor.underruns
        print(
            f"ASYNC SUMMARY | ticks sent {executor.sent_count} at {fps:.0f}Hz | "
            f"underrun ticks {executor.underruns} "
            f"({100.0 * executor.underruns / max(total, 1):.0f}%) | "
            f"replans {len(inf)} (every ~{executor.sent_count / max(len(inf), 1):.1f} ticks) | "
            f"infer p50 {np.percentile(inf, 50):.0f}ms p95 {np.percentile(inf, 95):.0f}ms | "
            f"skip p50 {np.percentile(sk, 50):.0f} | rejected {executor.n_rejected} | "
            f"clamped {executor.n_clamped}"
            + (f" | CLOSE LATCHED at tick {executor.latched_at_tick}"
               if executor.latched_at_tick is not None else "")
            + (f" | close commits {n_commits} (first at tick {first_commit_tick})"
               if n_commits else ""),
            flush=True,
        )
    return {
        "success": success,
        "steps": executor.sent_count,
        "displacement_mm": status.cube_displacement * 1000,
        "duration_s": time.perf_counter() - episode_start,
        "n_clamped": executor.n_clamped,
        "n_rejected": executor.n_rejected,
    }


def main():
    args = parse_args()
    logging.basicConfig(level=logging.INFO)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        logger.warning("CUDA requested (--device cuda) but unavailable — falling back to CPU.")
        device = torch.device("cpu")

    remote = args.policy_addr is not None
    if remote and args.async_exec:
        raise SystemExit("--policy_addr supports sync mode only (not --async_exec).")
    if remote and args.commit_close is not None:
        raise SystemExit("--commit_close needs a local policy (not --policy_addr).")

    # Grasp projection: does this policy emit (strategy, closure) or angles?
    # Getting this wrong is silent in both directions — a closure of 1.0 sent
    # as radians barely moves the gripper; an angle of 0.9 rad read as a
    # closure decodes to a near-full close every step — so the decision is
    # logged unconditionally.
    projection = None
    if args.grasp_projection == "on":
        projection = GraspProjection()
    elif args.grasp_projection == "auto":
        detected = detect_grasp_projection(args.checkpoint)
        if detected:
            projection = GraspProjection()
        elif detected is None:
            # REFUSE rather than guess. Assuming raw is the silent failure:
            # a projected policy's closure of 1.0 would be sent as 1.0 radian
            # (57 deg proximal), i.e. a partial close — the exact under-close
            # this projection exists to fix, with nothing in the log to say so.
            raise SystemExit(
                "Could not determine whether this policy was trained on the "
                "grasp projection"
                + (" (remote inference — there is no local checkpoint to "
                   "inspect)" if not args.checkpoint
                   else " (no readable normaliser stats)") + ".\n"
                "Refusing to guess: assuming raw angles would silently send a "
                "closure of 1.0 as 1.0 RADIAN and under-close every grasp.\n"
                "Pass --grasp_projection on (projected dataset) or off (raw "
                "joint angles) explicitly."
            )
    logger.info(
        f"Gripper action space: "
        f"{'(strategy, closure) -> decoded to angles' if projection else 'raw angles'}"
    )

    # Chunk-relative actions. Getting this wrong is as silent as the projection:
    # 8D offsets read as 11D per-step deltas would slice the rotation out of the
    # gripper channels and command centimetre steps every tick.
    chunk_relative_on = None
    if args.chunk_relative == "on":
        chunk_relative_on = True
    elif args.chunk_relative == "off":
        chunk_relative_on = False
    else:
        chunk_relative_on = detect_chunk_relative(args.checkpoint)
        if chunk_relative_on is None:
            raise SystemExit(
                "Could not determine whether this policy uses chunk-relative "
                "actions"
                + (" (remote inference — there is no local checkpoint to "
                   "inspect)" if not args.checkpoint
                   else " (no readable processor config)") + ".\n"
                "Refusing to guess: the two representations have different action "
                "widths and different meanings, and mixing them commands "
                "nonsense.\n"
                "Pass --chunk_relative on|off explicitly."
            )
    if chunk_relative_on and args.async_exec:
        raise SystemExit(
            "--chunk_relative needs sync mode (not --async_exec): the async "
            "executor runs chunks on its own thread and drops head actions "
            "there, so the converter's reference tracking is not wired through "
            "it. Run without --async_exec."
        )
    chunk_relative = None
    if chunk_relative_on:
        try:
            from grabette_chunkrel.chunk_relative import ChunkRelativeDeltas

            # Importing the PROCESSOR module is what registers the steps: the
            # @ProcessorStepRegistry.register decorators run at import time, and
            # make_pre_post_processors() below resolves the checkpoint's step
            # NAMES against that registry. The line above imports the maths only
            # — the decorators are in chunk_relative_processor — so without this
            # the checkpoint fails to load with a bare KeyError from lerobot.
            import grabette_chunkrel.chunk_relative_processor  # noqa: F401
        except ImportError as e:
            raise SystemExit(
                f"This checkpoint needs the grabette-chunkrel package ({e}).\n"
                "Install it where the policy runs:\n"
                "  uv pip install -e libs/grabette-chunkrel"
            ) from e
        chunk_relative = ChunkRelativeDeltas()
    logger.info(
        f"Motion action space: "
        f"{'chunk-relative offsets -> body-local deltas' if chunk_relative else 'per-step deltas'}"
    )

    policy = preprocessor = postprocessor = None
    client = remote_k = remote_img_wh = None
    remote_frames = 2
    arms = None

    if remote:
        # Lazy import: the whole point of remote mode is that the client
        # machine needs no checkpoint (and, on a bare robot box, no ficelle
        # client either unless this flag is actually used). open_client
        # dispatches on the address shape: an iroh ticket (starts with
        # "endpoint") gets IrohPolicyClient, anything else (HOST:PORT) gets
        # PolicyClient (websocket) — so --policy_addr transparently accepts
        # either, unchanged from the caller's point of view.
        try:
            from ficelle_client import open_client
        except ImportError as e:
            # An iroh ticket needs the [iroh] extra, and the old hint omitted it
            # — so following it produced a second failure one line later. The
            # address form says which is needed, so say the right one.
            iroh = args.policy_addr.startswith("endpoint") and ":" not in args.policy_addr
            raise SystemExit(
                "--policy_addr requires the ficelle_client package:\n"
                f"  uv pip install -e '<ficelle>/client{'[iroh]' if iroh else ''}'\n"
                + ("The [iroh] extra is required: this --policy_addr is an iroh "
                   "ticket, not a host:port." if iroh else
                   "A host:port address needs only the base package; add [iroh] "
                   "for an iroh ticket.")
            ) from e
        client_kw = {"jpeg_quality": args.jpeg_quality, "resize": args.resize}
        if args.policy_addr.startswith("endpoint") and ":" not in args.policy_addr:
            # iroh's default infer timeout (5 s) is tighter than a cold
            # server's FIRST inference (model warm-up on the big VLA
            # checkpoints: measured 30+ s for pi05 before the kernels are hot).
            client_kw["infer_timeout"] = 60.0
        client = open_client(args.policy_addr, **client_kw)
        metadata = client.metadata
        state_spec = metadata.get("observations", {}).get("observation.state", {})
        # The server's metadata has the cameras but not the action names, which
        # set the arm order the action splits in: read them from --checkpoint
        # (config only, no weights) when given, else fall back to camera order.
        arms = checkpoint_arms(PreTrainedConfig.from_pretrained(args.checkpoint) if args.checkpoint
                               else SimpleNamespace(input_features=metadata.get("observations", {})))
        n_arms = len(arms) if arms else 1
        if arms:
            logger.info(f"Multi-arm remote policy: arms {arms} (this order for --home_joints "
                        f"and --start_gripper)"
                        + ("" if args.checkpoint else
                           " — camera order; pass --checkpoint too to take it from the action names"))
        # 11D = per-step cartesian deltas [dp(3), dr6d(6), gripper(2)].
        #  8D = chunk-relative offsets [pos(3), rotvec(3), gripper(2)], which this
        #       loop differences into deltas itself — so the width that is correct
        #       here depends on --chunk_relative, exactly as for a local
        #       checkpoint. Checking against the server's metadata is the only
        #       cross-check available on this path: there is no local checkpoint.
        # Widths are per arm, times the number of arms.
        want_dim = (8 if chunk_relative is not None else 11) * n_arms
        if (metadata.get("action_dim") != want_dim
                or list(state_spec.get("frame_shape", [])) != [2 * n_arms]
                or metadata.get("n_obs_steps") not in (1, 2)):
            served = metadata.get("action_dim")
            hint = ""
            if served == 8 * n_arms and chunk_relative is None:
                hint = ("\nThis server is chunk-relative (8D per arm). Pass "
                        "--chunk_relative on.")
            elif served == 11 * n_arms and chunk_relative is not None:
                hint = ("\nThis server serves per-step deltas (11D per arm), but "
                        "--chunk_relative is on. Pass --chunk_relative off.")
            raise SystemExit(
                f"--policy_addr server at {args.policy_addr} reports action_dim="
                f"{served}, state frame_shape="
                f"{state_spec.get('frame_shape')}, n_obs_steps={metadata.get('n_obs_steps')} "
                f"— expected action_dim={want_dim}.{hint}\n"
                "This eval supports 11D-cartesian (or 8D chunk-relative) actions "
                "with 2D gripper state per arm, and n_obs_steps 1 (Pi0/Pi0.5 single "
                "frame) or 2 (Diffusion pair)."
            )
        joint_mode = False
        use_relative_proprio = False
        # 1 = single-frame policies (Pi0/Pi0.5): unstacked wire shapes;
        # 2 = frame-history policies (Diffusion): stacked (2, ...) arrays.
        remote_frames = int(metadata["n_obs_steps"])
        server_n_action_steps = metadata["n_action_steps"]
        remote_k = (min(args.n_action_steps, server_n_action_steps)
                    if args.n_action_steps is not None else server_n_action_steps)
        h, w, _c = metadata["observations"][
            f"observation.images.{arms[0]}_cam0" if arms else "observation.images.cam0"]["frame_shape"]
        remote_img_wh = (w, h)
        logger.info(
            f"Remote policy: {metadata.get('policy_type')} from {metadata.get('checkpoint')} "
            f"@ {args.policy_addr} | n_action_steps used={remote_k} | "
            f"image wire shape {(remote_frames, h, w, 3) if remote_frames > 1 else (h, w, 3)}"
        )
    else:
        # ---- Load policy (any type: diffusion / act / pi0_fast / ...) ----
        logger.info(f"Loading policy from {args.checkpoint}")
        policy = _load_policy_any(args.checkpoint)
        logger.info(f"Loaded policy type: {policy.config.type}")
        if (args.commit_close is not None and not args.async_exec
                and not (hasattr(policy, "predict_action_chunk") and hasattr(policy, "_action_queue"))):
            raise SystemExit(f"--commit_close in sync mode needs a policy with predict_action_chunk "
                             f"and _action_queue (e.g. ACT); {policy.config.type} lacks them.")
        # Optional re-planning-cadence override. Smaller n_action_steps re-infers
        # more often (tighter closed loop), which matters a lot for policies that
        # drift off-distribution during open-loop chunk execution — ACT in
        # particular is designed for very frequent re-planning / temporal
        # ensembling, and executing long chunks (its trained default of 8+) can
        # cause it to wander off the grasp manifold and never trigger the close.
        if args.n_action_steps is not None:
            logger.info(
                f"Overriding n_action_steps: {policy.config.n_action_steps} -> {args.n_action_steps}"
            )
            policy.config.n_action_steps = args.n_action_steps
            # A chunk only holds chunk_size actions: asking for more silently
            # re-plans every chunk_size steps instead.
            chunk_size = getattr(policy.config, "chunk_size", None)
            if chunk_size is not None and args.n_action_steps > chunk_size:
                logger.warning(
                    f"--n_action_steps {args.n_action_steps} > the checkpoint's chunk_size "
                    f"{chunk_size}: the policy will re-plan every {chunk_size} steps."
                )
        policy.to(device)
        policy.eval()
        # The preprocessor's DeviceProcessorStep is restored from the checkpoint's
        # saved processor config (device baked in as "cuda"), which overrides
        # policy.config.device. Override it explicitly so observations land on the
        # same device as the weights — otherwise --device cpu crashes with an
        # input(cuda)/weight(cpu) mismatch. (The postprocessor already targets cpu.)
        preprocessor, postprocessor = make_pre_post_processors(
            policy.config,
            pretrained_path=args.checkpoint,
            preprocessor_overrides={"device_processor": {"device": str(device)}},
        )

        if chunk_relative is not None:
            # The checkpoint's postprocessor ends with the inverse step, which
            # rebuilds absolute poses from a reference. Eval wants the offsets
            # themselves — it differences them for SendCartesianDelta — and the
            # step would refuse anyway, having no measured reference to use.
            before = len(postprocessor.steps)
            postprocessor.steps = [
                st for st in postprocessor.steps
                if "AbsoluteFromChunkRelative" not in type(st).__name__
            ]
            logger.info(f"Removed {before - len(postprocessor.steps)} inverse "
                        "chunk-relative step(s) from the postprocessor "
                        "(eval consumes the offsets directly)")

        # Widths now; what they MEAN once the arm's joint count is known,
        # which takes the server - see resolve_action_space.
        state_dim = policy.config.robot_state_feature.shape[0]
        action_dim = policy.config.action_feature.shape[0]
        arms = checkpoint_arms(policy.config)
        if arms:
            # Per-arm widths from here on: each arm's block is a single-arm action.
            state_dim //= len(arms)
            action_dim //= len(arms)
            if args.async_exec:
                raise SystemExit(f"Multi-arm checkpoint ({', '.join(arms)}): --async_exec is "
                                 "single-arm only; run the sync loop.")
            logger.info(f"Multi-arm checkpoint: arms {arms} (this order for --home_joints "
                        f"and --start_gripper)")
        # Cross-check the representation against the checkpoint's own width, so a
        # wrong --chunk_relative fails at load rather than on the arm.
        if chunk_relative is not None and action_dim != 8:
            raise SystemExit(
                f"--chunk_relative expects 8D actions (pos3, rotvec3, gripper2) "
                f"but this checkpoint emits {action_dim}D. Either the flag is "
                "wrong or the checkpoint is not chunk-relative."
            )

    # ---- Connect to simulator ----
    from openarm_gripette_simu.proto import arm_pb2, arm_pb2_grpc, gripper_pb2, gripper_pb2_grpc

    # One entry per arm, in the checkpoint's arm order; a single-arm policy has one.
    arm_channels = [grpc.insecure_channel(a)
                    for a in per_arm_addrs(args.arm_addr, arms, "--arm_addr")]
    gripper_channels = [grpc.insecure_channel(a)
                        for a in per_arm_addrs(args.gripper_addr, arms, "--gripper_addr")]
    arm_stubs = [arm_pb2_grpc.ArmServiceStub(c) for c in arm_channels]
    gripper_stubs = [gripper_pb2_grpc.GripperServiceStub(c) for c in gripper_channels]
    n_arms = len(arm_stubs)
    arm_stub, gripper_stub = arm_stubs[0], gripper_stubs[0]

    for s in arm_stubs:
        s.Ping(arm_pb2.ArmPingRequest())
    for s in gripper_stubs:
        s.Ping(gripper_pb2.PingRequest())
    # The Gripette boots with torque off. A goal is accepted and ignored until
    # SetTorque(enable=True); the service does not do that itself.
    for s in gripper_stubs:
        resp = s.SetTorque(gripper_pb2.TorqueCommand(enable=True))
        if not resp.success:
            raise SystemExit(f"Gripper torque enable failed: {resp.error}")
    logger.info("Gripper torque enabled")
    logger.info("Connected to simulator")

    # How many joints does the arm on the other end actually have? Asked of the
    # SERVER rather than taken from a flag or an arm registry: it cannot then
    # disagree with the thing being driven, and the failure mode of a flag that
    # disagreed would be a wrong-width command, not an error. 7 on the OpenArm,
    # 6 on the reBot.
    arm_dofs = [len(s.GetArmState(arm_pb2.GetArmStateRequest()).joint_positions) for s in arm_stubs]
    if len(set(arm_dofs)) != 1:
        raise SystemExit(f"The arms report different joint counts {dict(zip(arms, arm_dofs))}.")
    arm_dof = arm_dofs[0]
    logger.info(f"Arm reports {arm_dof} joints")

    if args.home_joints is not None and len(args.home_joints) != arm_dof * n_arms:
        raise SystemExit(
            f"--home_joints has {len(args.home_joints)} values but the arm has "
            f"{arm_dof} joints" + (f" (x{n_arms} arms)" if n_arms > 1 else "") + ". Reset would "
            "be handed a pose of the wrong width.")
    home_joints = ([args.home_joints[i * arm_dof:(i + 1) * arm_dof] for i in range(n_arms)]
                   if args.home_joints is not None else [None] * n_arms)
    if len(args.start_gripper) not in (2, 2 * n_arms):
        raise SystemExit(f"--start_gripper takes 2 values, or 2 per arm ({2 * n_arms}).")
    grip_refs = [tuple(args.start_gripper[2 * i:2 * i + 2]) if len(args.start_gripper) > 2
                 else tuple(args.start_gripper) for i in range(n_arms)]

    if not args.policy_addr:
        joint_mode = resolve_action_space(action_dim, arm_dof, chunk_relative,
                                          args.checkpoint)
        use_relative_proprio = (state_dim > 2) and not joint_mode
        if arms and joint_mode:
            raise SystemExit("Multi-arm checkpoints are Cartesian (per-step deltas or "
                             "chunk-relative). Joint space is single-arm only.")
        logger.info(
            f"Policy: action_space={'joint' if joint_mode else 'cartesian'}, "
            f"state_dim={state_dim}, action_dim={action_dim}, "
            f"n_action_steps={policy.config.n_action_steps}"
        )

    # Cartesian policies on the OpenArm: the frame their deltas/poses are in
    # (I1, #42). Joint space has no Cartesian frame; other arms (reBot) drive
    # their own frame, no conversion. Everything below talks to the arm
    # through this stub (P / no conversion: the stub itself).
    if not joint_mode:
        pose_frame = pose_frame_for_arm(args.pose_frame, args.checkpoint, arm_dof)
        if pose_frame is None:
            logger.info(f"{arm_dof}-joint arm (not the OpenArm): no pose-frame conversion")
        else:
            logger.info(f"Policy pose frame: {pose_frame}")
            # cad_oak_l is a right-arm, pre-#42 frame: no left-arm conversion exists.
            if n_arms > 1 and pose_frame != "P":
                raise SystemExit(f"--pose_frame {pose_frame} is single (right) arm only; "
                                 "multi-arm checkpoints run in P.")
            arm_stubs = [wrap_pose_frame(s, arm_pb2, pose_frame) for s in arm_stubs]
            arm_stub = arm_stubs[0]

    # Persistent camera stream: opened ONCE for the whole run. Opening a fresh
    # gRPC stream per observation blocked ~200 ms/step (measured), silently
    # turning the 50 Hz control loop into a ~5 Hz one.
    cameras = [CameraStream(s, gripper_pb2) for s in gripper_stubs]
    for c in cameras:
        c.get()  # block until the first frame arrives
    camera = cameras[0]
    logger.info("Camera stream up")
    lift_check = LiftCollisionCheck.for_arms(arm_stubs, arm_pb2, arms, args.home_lift)
    lift_checks = [partial(lift_check, i) if lift_check else None for i in range(n_arms)]

    # ---- SAFETY: never leave the gripper clamped on exit ----------------
    # The servo holds its last commanded goal, so a run that ends while the
    # gripper is closed (normal end, Ctrl-C, or a crash) leaves it squeezing at
    # the torque cap indefinitely. Observed on the real gripper 2026-07-28:
    # found at prox 1.387 with load pinned at 250 long after a killed run —
    # hard on the motor, and the NEXT episode then starts with the policy
    # observing a CLOSED gripper, which is out of distribution (every demo
    # starts open) and makes it predict lift/hold instead of approach/close.
    # atexit covers normal return, KeyboardInterrupt and exceptions; a SIGKILL
    # (kill -9) cannot be caught, so after one of those, reopen manually.
    # Ordering matters: the reopen is an RPC, so it must happen BEFORE the
    # channels are closed. Hence ONE idempotent teardown that reopens and then
    # releases resources, called explicitly at the end of main() and registered
    # with atexit for the abnormal paths.
    def _reopen_and_home(when):
        for g_stub, ref in zip(gripper_stubs, grip_refs):
            try:
                g_stub.SendMotorCommand(gripper_pb2.MotorCommand(
                    motor1_goal=float(ref[0]),
                    motor2_goal=float(ref[1]),
                    motor1_torque_limit=float(args.grip_torque_limit),
                    motor2_torque_limit=float(args.grip_torque_limit),
                ))
                print(f"gripper reopened to {ref} {when}", flush=True)
            except Exception as e:  # noqa: BLE001 — best-effort teardown
                print(f"WARNING: could not reopen the gripper {when}: {e}", flush=True)
        if args.return_home:
            # Reset blocks until the ramp is done, so it must also run before
            # the channels close.
            for a_stub, home, check in zip(arm_stubs, home_joints, lift_checks):
                try:
                    resp = lift_then_reset(a_stub, arm_pb2, home, args.home_lift, args.fps, check)
                    if resp.success:
                        print(f"arm returned home {when}", flush=True)
                    else:
                        print(f"WARNING: return home failed: {resp.error}", flush=True)
                except Exception as e:  # noqa: BLE001 — best-effort teardown
                    print(f"WARNING: could not return the arm home {when}: {e}", flush=True)
        _teardown.at_home = True

    def _teardown():
        if getattr(_teardown, "done", False):
            return
        _teardown.done = True
        if not getattr(_teardown, "at_home", False):
            _reopen_and_home("on exit")
        for close in ([c.stop for c in cameras]
                      + [c.close for c in arm_channels + gripper_channels]):
            try:
                close()
            except Exception:  # noqa: BLE001 — already going away
                pass

    atexit.register(_teardown)

    # ---- Evaluation loop ----
    results = []
    logger.info(
        f"\nStarting evaluation: {args.num_episodes} episodes, "
        f"max {args.max_steps} steps/episode at {args.fps} Hz\n"
    )

    for ep in range(args.num_episodes):
        # Reset environment with randomization. --home_joints overrides the
        # server's built-in home: with relative (camera-local delta) policies
        # the start pose anchors the entire trajectory, so it must reproduce
        # the demos' start camera view. --no_reset skips the move entirely
        # (hand-placed start; the server resynced its integrator at torque-on).
        if args.no_reset:
            logger.info("--no_reset: starting from the arm's current pose")
        else:
            # Only the previous episode's end pose is near the table; with
            # --return_home the arm is already home, before the first episode
            # it is wherever the operator left it.
            lift = args.home_lift if ep > 0 and not args.return_home else 0.0
            reset_resps = [lift_then_reset(s, arm_pb2, home, lift, args.fps, check)
                           for s, home, check in zip(arm_stubs, home_joints, lift_checks)]
            if not all(r.success for r in reset_resps):
                logger.error(f"Reset failed: {'; '.join(r.error for r in reset_resps if not r.success)}")
                continue
            reset_resp = reset_resps[0]

        # Re-set the gripper opening between episodes. arm_stub.Reset() only
        # re-randomizes the arm/cube; without this, the gripper retains the
        # closed state from the previous episode's grasp + lift. The opening
        # must match the demos' typical FIRST-FRAME state (--start_gripper):
        # a fully-open (0,0) start is itself out of distribution for datasets
        # recorded with a partially-squeezed trigger (real Grabette demos).
        for g_stub, ref in zip(gripper_stubs, grip_refs):
            g_stub.SendMotorCommand(gripper_pb2.MotorCommand(motor1_goal=ref[0], motor2_goal=ref[1]))

        # Reset policy action queue (remote mode keeps its queue client-side —
        # nothing to reset here, run_episode starts each episode with a fresh
        # local action_queue).
        if policy is not None:
            policy.reset()
        _teardown.at_home = False

        # Small delay for physics to settle (and for gripper to actually open)
        time.sleep(0.5)

        # Capture start pose for relative proprioception (after reset). Each arm
        # is relative to its own start: one shared origin would put the second
        # arm's state in the first arm's frame.
        starts = ([capture_start_pose(s, arm_pb2) for s in arm_stubs] if use_relative_proprio
                  else [(None, None)] * n_arms)
        start_pos, start_rot = starts[0]

        if args.no_reset:
            logger.info(f"Episode {ep + 1}/{args.num_episodes} — from current arm pose")
        else:
            logger.info(
                f"Episode {ep + 1}/{args.num_episodes} — "
                f"cube at ({reset_resp.cube_x:.3f}, {reset_resp.cube_y:.3f}, {reset_resp.cube_z:.3f})"
            )

        # Fresh assist state per EPISODE — it latches a grasp and tracks
        # arm/disarm across ticks, so it must not leak between episodes.
        assists = [GripAssist(
            args.grip_assist, ref=ref,
            min_close=args.assist_min_close,
            stable_ticks=args.assist_stable_ticks,
            stable_eps=args.assist_stable_eps,
            step=args.assist_step, max_extra=args.assist_max_extra,
            dwell_ticks=args.assist_dwell_ticks,
            confirm_ticks=args.assist_confirm_ticks,
            lag=args.assist_lag, settle_eps=args.assist_settle_eps,
            squeeze=args.assist_squeeze,
        ) if args.grip_assist is not None else None for ref in grip_refs]
        assist = assists[0]
        # Each arm differences its own chunk, so each needs its own converter.
        arm_dicts = ([{"name": n, "arm_stub": a, "gripper_stub": g, "camera": c, "grip_ref": r,
                       "grip_assist": s, "start_pos": sp, "start_rot": sr,
                       "chunk_relative": type(chunk_relative)() if chunk_relative else None}
                      for n, a, g, c, r, s, (sp, sr) in zip(arms, arm_stubs, gripper_stubs,
                                                            cameras, grip_refs, assists, starts)]
                     if arms else None)

        if args.async_exec:
            if joint_mode or use_relative_proprio:
                raise SystemExit("--async_exec supports gripper-only (2D state) cartesian models only.")
            result = run_episode_async(
                policy=policy,
                preprocessor=preprocessor,
                postprocessor=postprocessor,
                arm_stub=arm_stub,
                gripper_stub=gripper_stub,
                arm_pb2=arm_pb2,
                gripper_pb2=gripper_pb2,
                camera=camera,
                device=device,
                max_steps=args.max_steps,
                fps=args.fps,
                success_check_freq=args.success_check_freq,
                task=args.task,
                clamp_pos_m=(args.clamp_pos_mm / 1000.0) if args.clamp_pos_mm else None,
                clamp_rot_rad=(np.deg2rad(args.clamp_rot_deg)) if args.clamp_rot_deg else None,
                translation_gain=args.translation_gain,
                latch_close=args.latch_close,
                commit_close=args.commit_close,
                grip_gain=args.grip_gain,
                grip_ref=tuple(args.start_gripper),
                grip_torque_limit=args.grip_torque_limit,
                log_deltas=args.log_deltas,
                log_latency=args.log_latency,
                dump_dir=(f"{args.dump_obs}/ep{ep:03d}" if args.dump_obs else None),
            )
        else:
            result = run_episode(
            policy=policy,
            preprocessor=preprocessor,
            postprocessor=postprocessor,
            arm_stub=arm_stub,
            gripper_stub=gripper_stub,
            arm_pb2=arm_pb2,
            gripper_pb2=gripper_pb2,
            camera=camera,
            device=device,
            max_steps=args.max_steps,
            fps=args.fps,
            success_check_freq=args.success_check_freq,
            debug=args.debug,
            log_gripper=args.log_gripper,
            grip_gain=args.grip_gain,
            grip_ref=tuple(args.start_gripper),
            grip_torque_limit=args.grip_torque_limit,
            latch_close=args.latch_close,
            commit_close=args.commit_close,
            grip_assist=assist,
            grasp_projection=projection,
            chunk_relative=chunk_relative,
            assist_log=args.assist_log,
            log_deltas=args.log_deltas,
            log_latency=args.log_latency,
            dump_dir=(f"{args.dump_obs}/ep{ep:03d}" if args.dump_obs else None),
            use_relative_proprio=use_relative_proprio,
            start_pos=start_pos,
            start_rot=start_rot,
            task=args.task,
            joint_mode=joint_mode,
            clamp_pos_m=(args.clamp_pos_mm / 1000.0) if args.clamp_pos_mm else None,
            clamp_rot_rad=(np.deg2rad(args.clamp_rot_deg)) if args.clamp_rot_deg else None,
            translation_gain=args.translation_gain,
            max_ticks=args.max_ticks,
            skip_stale=args.skip_stale,
            client=client,
            remote_k=remote_k,
            remote_img_wh=remote_img_wh,
            remote_frames=remote_frames,
            arms=arm_dicts,
        )
        for name, a in zip(arms or [None], assists):
            if a is None:
                continue
            # Per-episode assist bookkeeping: did it engage, did it find
            # contact, and how much extra closure the policy was short by
            # (offset = the measured under-close, useful for A/B analysis).
            print(f"GRIP ASSIST{f' ({name})' if name else ''} | final state {a.state} | extra "
                  f"closure {a.offset:+.3f} rad | contacts {a.n_gripped} | "
                  f"empty top-ups {a.n_exhausted} | first engaged at step "
                  f"{a.trigger_step}", flush=True)

        # On the REAL arm GetSuccessStatus is a stub (no object tracking), so
        # result["success"] is meaningless there: ask the operator instead and
        # append every episode to a JSONL so A/B sessions produce real numbers.
        if args.ask_success:
            ans = input(f"  Episode {ep + 1}: grasp success? [y/N] ").strip().lower()
            result["success"] = ans in ("y", "yes", "o", "oui")
            with open(args.ask_success, "a") as f:
                f.write(_json.dumps({
                    "episode": ep, "success": result["success"],
                    "steps": result["steps"], "checkpoint": args.checkpoint,
                    "n_action_steps": args.n_action_steps, "fps": args.fps,
                }) + "\n")
        results.append(result)
        if args.return_home:
            _reopen_and_home(f"after episode {ep + 1}")

        status_str = "SUCCESS" if result["success"] else "FAIL"
        logger.info(
            f"  -> {status_str} | steps: {result['steps']:>3d} | "
            f"displacement: {result['displacement_mm']:.1f}mm | "
            f"time: {result['duration_s']:.1f}s"
        )

    # ---- Summary ----
    num_success = sum(r["success"] for r in results)
    num_total = len(results)
    success_rate = num_success / num_total * 100 if num_total > 0 else 0
    avg_displacement = np.mean([r["displacement_mm"] for r in results])
    avg_steps = np.mean([r["steps"] for r in results])
    success_results = [r for r in results if r["success"]]
    avg_success_steps = np.mean([r["steps"] for r in success_results]) if success_results else 0

    print(f"\n{'=' * 60}")
    print("  EVALUATION SUMMARY")
    print(f"{'=' * 60}")
    per_arm = f" x{n_arms}" if n_arms > 1 else ""
    print(f"  State mode:       {'relative proprio (11D)' if use_relative_proprio else 'gripper only (2D)'}{per_arm}")
    print(f"  Episodes:         {num_total}")
    print(f"  Success rate:     {num_success}/{num_total} ({success_rate:.1f}%)")
    print(f"  Avg displacement: {avg_displacement:.1f} mm")
    print(f"  Avg steps (all):  {avg_steps:.0f}")
    if success_results:
        print(f"  Avg steps (success): {avg_success_steps:.0f}")
    if args.clamp_pos_mm or args.clamp_rot_deg:
        total_clamped = sum(r.get("n_clamped", 0) for r in results)
        print(f"  Action clamp:     pos<={args.clamp_pos_mm}mm rot<={args.clamp_rot_deg}deg "
              f"({total_clamped} steps clamped across {num_total} eps)")
    print(f"{'=' * 60}")

    if args.debug and _DEBUG_GUI:
        cv2.destroyAllWindows()
    # Reopens the gripper, then stops the camera and closes the channels (also
    # registered with atexit, and idempotent, so abnormal exits are covered).
    _teardown()


if __name__ == "__main__":
    main()
