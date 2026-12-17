# ruff: noqa: N802  # gRPC servicer methods use PascalCase (protobuf convention)
"""gRPC ArmService server for a real OpenArm (7-DOF, no gripper on CAN).

This server exposes the same ArmService API as `openarm_gripette_simu`, but drives
a real Pollen OpenArm via CAN. It uses the Placo `Kinematics` class and URDF from
`openarm_gripette_model` for bit-for-bit FK/IK compatibility with the simulator.

The **Gripette has its own gRPC service** (same API as `gripper.proto`) running
independently. The eval client connects to two separate endpoints:

  - ArmService     → this server (arm control via CAN)
  - GripperService → the Gripette's own service (camera + gripper motors)

So this script implements ONLY the ArmService.

Behavioral notes:
  - SendCartesianDelta: accumulates on an internal target, runs IK, sends to CAN.
    Identical semantics to the simulator. The IK is limited to the driver's own
    joint limits (minus 3 deg), and a collision gate (right arm) refuses any
    solution within 10 mm of the arm itself or its pedestal: the arm holds.
  - Reset: interpolates smoothly to the home pose (can't teleport a real arm).
    Cube randomization is a no-op — returns dummy cube coords for API compat.
  - GetSuccessStatus: always returns goal_reached=False (no cube tracking here).

Prerequisites: CAN bus setup + firmware-zero calibration — see README.md.

Usage (on the CAN-connected machine):
  uv run python -m openarm_gripette.grpc_server_real \\
      --can_port can0 --side right --arm_port 50052

Then, from the inference machine, point the eval / teleop client at
`--arm_addr <robot-ip>:50052` (see policies/DiffusionPolicy/README.md).
"""

import argparse
import logging
import threading
import time
from concurrent import futures

import grpc
import numpy as np

# The ArmService implementation is shared with every other Gripette-equipped
# arm, so sim and real and OpenArm and reBot cannot drift apart behaviourally.
# This module supplies only the OpenArm-specific half: the ArmInterface over
# LeRobot/Damiao, the home pose, and the CLI.
from gripette_core.arm_service import DEFAULT_MAX_TARGET_LEAD_MM, INTERP_MODES, ArmServicer, CommandRefused

# Kinematics + proto stubs from the simulator package (ensures bit-for-bit match)
from openarm_gripette_model import names
from openarm_gripette_simu import Kinematics
from openarm_gripette_simu.collision_gate import GATE_MARGIN
from openarm_gripette_simu.kinematics import driver_ik_limits
from openarm_gripette_simu.proto import arm_pb2_grpc

from openarm_gripette import OpenArm7Follower, OpenArm7FollowerConfig
from openarm_gripette.joint_map import model_to_driver

logger = logging.getLogger(__name__)

# Default safe home pose (matches simulator START_JOINTS). The same vector on
# both sides: the left model is the right one mirrored with joint signs
# (-1,-1,-1,+1,-1,-1,-1) (verified on the real left arm 2026-12-07), and only
# the elbow (+1) is nonzero here.
HOME_JOINTS_RAD = np.array([0.0, 0.0, 0.0, 1.57, 0.0, 0.0, 0.0])

# Reset interpolation: move from current to home over this many seconds.
RESET_DURATION_S = 3.0
RESET_HZ = 50

# --side -> model side prefix: the side selects the model (r_openarm /
# l_openarm), its joint names, the home pose and its control frame.
SIDE_PREFIX = {"right": "r", "left": "l"}


def default_arm_joint_map(side: str) -> list[str]:
    """Default --arm_joint_map of a side ("r"/"l"): model joint (ArmSpec order)
    -> driver motor name, the mapping mirror_arm.py uses (joint_map)."""
    return [f"{j}={m}" for j, m in model_to_driver(side).items()]


# The right arm's default map (historical constant).
DEFAULT_ARM_JOINT_MAP = default_arm_joint_map("r")

# Collision gate margin (mm): the gate's own default, justified in collision_gate.py.
COLLISION_MARGIN_MM = GATE_MARGIN * 1000.0
# Latch after this long of uninterrupted gate refusals (s): the policy is pushing into the
# obstacle, not passing by it.
COLLISION_GATE_LATCH_S = 1.0

# LeRobot's OpenArm driver uses degrees; simulator/policy use radians.
DEG_TO_RAD = np.pi / 180.0
RAD_TO_DEG = 180.0 / np.pi


# ---------------------------------------------------------------------------
# Arm wrapper: unit conversion + joint-name mapping
# ---------------------------------------------------------------------------


class ArmInterface:
    """OpenArm's implementation of `gripette_core.arm_service.ArmInterface`.

    Adapter between the simulator's joint API (radians, <side>_arm_* names) and
    LeRobot's OpenArm7Follower (degrees, joint_1..joint_7 names).

    Caches the most recent joint read with a short TTL so that GetArmState and
    SendCartesianDelta called within the same control cycle share a single CAN
    refresh. Without this, every inference step triggers two full refreshes
    (one for client-side state, one for IK), doubling bus load and packet drops.
    """

    def __init__(
        self,
        robot: OpenArm7Follower,
        arm_joint_map: dict[str, str],
        joint_names,
        state_cache_ttl_s: float = 0.02,
    ):
        self._robot = robot
        self._arm_joint_map = arm_joint_map  # sim_name -> lerobot_name
        # joint_names: the model's arm joints in ArmSpec order (names.arm_joints(side)).
        self._lerobot_arm_names = [arm_joint_map[n] for n in joint_names]
        self._lock = threading.Lock()
        self._state_cache_ttl = state_cache_ttl_s
        self._cached_positions_rad: np.ndarray | None = None
        self._cached_positions_ts: float = 0.0
        # Set by the servicer (its setpoint gate): asked when the driver holds a command back because
        # the arm is too far from it (max_relative_target).
        self.clamp_gate = None

    def clip_to_limits(self, q: np.ndarray) -> np.ndarray:
        """q (rad) as the driver clips it to its joint limits (send_action, step 1)."""
        lim = self._robot.config.joint_limits
        lo, hi = np.array([lim.get(n, (-np.inf, np.inf)) for n in self._lerobot_arm_names], float).T
        return np.clip(q, lo * DEG_TO_RAD, hi * DEG_TO_RAD)

    def _check_limited(self, goal_deg: dict[str, float], present_deg: dict[str, float]):
        q, measured = (np.array([d[n] for n in self._lerobot_arm_names]) * DEG_TO_RAD
                       for d in (goal_deg, present_deg))
        reason = self.clamp_gate(q, measured)
        if reason:
            raise CommandRefused(reason, measured)

    def get_positions(self) -> np.ndarray:
        """Read arm joint positions in radians, in model order (<side>_arm_pitch, ...).

        Returns a cached value if the last refresh is within state_cache_ttl_s.
        """
        now = time.monotonic()
        if (
            self._cached_positions_rad is not None
            and (now - self._cached_positions_ts) < self._state_cache_ttl
        ):
            return self._cached_positions_rad.copy()
        with self._lock:
            # Double-checked: another thread may have refreshed while we waited.
            now = time.monotonic()
            if (
                self._cached_positions_rad is not None
                and (now - self._cached_positions_ts) < self._state_cache_ttl
            ):
                return self._cached_positions_rad.copy()
            obs = self._robot.get_observation()
            positions_deg = np.array(
                [obs[f"{name}.pos"] for name in self._lerobot_arm_names], dtype=np.float64
            )
            self._cached_positions_rad = positions_deg * DEG_TO_RAD
            self._cached_positions_ts = time.monotonic()
            return self._cached_positions_rad.copy()

    def send_command_rad(self, joint_angles_rad: np.ndarray, joint_vel_rad_s: np.ndarray | None = None):
        """Send arm joint commands (radians, in simulator order), optionally with
        the joint velocity reference (rad/s) for the motors' MIT damping term."""
        joint_angles_deg = joint_angles_rad * RAD_TO_DEG
        action = {
            f"{self._lerobot_arm_names[i]}.pos": float(joint_angles_deg[i])
            for i in range(len(joint_angles_rad))
        }
        check = None if self.clamp_gate is None else self._check_limited
        with self._lock:
            if joint_vel_rad_s is None:
                self._robot.send_action(action, limited_check=check)
                return
            velocity_deg_s = {
                name: float(v * RAD_TO_DEG) for name, v in zip(self._lerobot_arm_names, joint_vel_rad_s)
            }
            self._robot.send_action(action, velocity_deg_s=velocity_deg_s, limited_check=check)

    def set_torque(self, enable: bool):
        """Enable/disable torque on all arm motors (Damiao enable/disable).

        Disable = motors freewheel; the arm falls under gravity.

        The Damiao enable/disable frames are fire-and-forget in LeRobot: a
        motor that misses the frame stays in its previous state and the driver
        only logs it at DEBUG level (observed in practice: joint_7 kept torque
        after a server shutdown). Send TWO full passes with a pause so a
        single lost frame can't silently leave a motor powered.
        """
        with self._lock:
            for _ in range(2):
                if enable:
                    self._robot.bus.enable_torque(num_retry=2)
                else:
                    self._robot.bus.disable_torque(num_retry=2)
                time.sleep(0.05)


# ---------------------------------------------------------------------------
# CLI + server setup
# ---------------------------------------------------------------------------


def parse_args():
    p = argparse.ArgumentParser(description="gRPC ArmService for real OpenArm (7-DOF, no gripper)")
    p.add_argument("--can_port", type=str, default="can0", help="CAN interface name")
    p.add_argument(
        "--side",
        type=str,
        default="right",
        choices=["left", "right"],
        help="Arm side. Selects the model (r_openarm / l_openarm), its joint names, "
        "the home pose and the control frame (<side>_control). Both sides use the "
        "same default control offset in their own <side>_dcam_left "
        "(openarm_gripette_model.control_frame.DEFAULT_OFFSET) unless --camera_calib is given.",
    )
    p.add_argument(
        "--ik_orientation_weight",
        type=float,
        default=10.0,
        help="Placo frame-task orientation weight. Default 10.0 on real (sim "
        "uses 1.0). 100:1 position-priority leaks rotation into wrist_yaw "
        "when translating image-right or image-down at the standard home pose "
        "— observable in cartesian_square as a visible camera yaw on edges "
        "perpendicular to the optical axis. Bumping to 10 keeps orientation "
        "held at the cost of <1 mm position error per step. Try 50+ only if "
        "10 still shows yaw drift; trades more position accuracy.",
    )
    p.add_argument(
        "--ik_position_weight",
        type=float,
        default=100.0,
        help="Placo frame-task position weight. Default 100.0 (same as sim).",
    )
    p.add_argument(
        "--max_relative_target",
        type=float,
        default=8.0,
        help="Max per-step joint motion in degrees (safety limit). Each command "
        "then does an extra CAN sync_read to check current position — costs one "
        "full bus transaction. Pass a large value (e.g. 180) to effectively "
        "disable the clamp while still paying the read cost, or remove the "
        "`max_relative_target` kwarg in the config to skip it entirely.",
    )
    p.add_argument("--arm_port", type=int, default=50052, help="gRPC listen port")
    p.add_argument(
        "--kp_scale",
        type=float,
        default=1.0,
        help="Multiplier applied to all MIT position_kp values at startup. "
        "Useful for taming a stiff controller without editing the config: "
        "0.5 halves all kp (softer tracking, smoother under sparse commands), "
        "2.0 doubles them (stiffer).",
    )
    p.add_argument(
        "--kd_scale",
        type=float,
        default=1.0,
        help="Multiplier applied to all MIT position_kd values at startup. "
        "Typically scale kd ~ sqrt(kp_scale) to preserve damping ratio; in "
        "practice leave at 1.0 first and tune from there.",
    )
    p.add_argument(
        "--interp_hz",
        type=float,
        default=50.0,
        help="Joint-space setpoint interpolator rate (Hz). The interpolator "
        "thread sends MIT commands at this rate, filling in the time between "
        "sparse Cartesian delta RPCs with a smooth joint trajectory.",
    )
    p.add_argument(
        "--interp_alpha",
        type=float,
        default=0.3,
        help="Exponential approach rate per interp tick: next = cur + alpha * (target - cur). "
        "Smaller = smoother + more lag (e-folding time = 1 / (alpha * interp_hz)). "
        "Typical range 0.1 (heavy smoothing, ~100ms lag at 50Hz) to 0.5 (light smoothing, ~40ms lag).",
    )
    p.add_argument(
        "--interp_mode",
        choices=list(INTERP_MODES),
        default="ff2",
        help="Joint setpoint interpolator: 'ff2' (default) = critically damped 2nd-order filter with a "
        "velocity feedforward from successive IK targets (zero lag on constant-velocity motion; "
        "--interp_alpha unused); 'exp' = the older --interp_alpha exponential filter (~120 ms lag on the "
        "real arms, interp_bench.py).",
    )
    p.add_argument(
        "--motor_vel_ff",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Send the interpolated joint velocity as the motors' MIT velocity reference, so the damping "
        "term (kd) tracks the motion instead of braking it toward zero speed (on by default; "
        "--no-motor_vel_ff sends 0 as before). Bench on both arms with ff2: lag 25-45 ms, p95 error "
        "3-9 mm at 0.03-0.10 m/s, no static offset.",
    )
    p.add_argument(
        "--max_ik_jump_deg",
        type=float,
        default=15.0,
        help="IK-jump watchdog: max per-joint change between two consecutive "
        "Placo IK solutions, in degrees. If any joint exceeds this in one step, "
        "the Cartesian delta is REJECTED (integrator rolled back). This is the "
        "specific guard against singularity-driven branch flips that the OOD "
        "Cartesian watchdog and per-step motor clamp can't catch. "
        "Set <= 0 to disable. Typical: 10–20°. Default: 15.",
    )
    p.add_argument(
        "--max_ik_jump_violations",
        type=int,
        default=2,
        help="After N consecutive IK-jump rejections, disable the interpolator "
        "and re-sync the integrator to the current FK pose. Forces the operator "
        "to home before further motion. Default: 2.",
    )
    p.add_argument(
        "--max_target_lead_mm",
        type=float,
        default=DEFAULT_MAX_TARGET_LEAD_MM,
        help="Contact guard (TRIP-ONLY): reject any delta that would put the "
        "integrator TARGET more than this far (mm) ahead of the MEASURED pose "
        "AND increase the lead. Bounds press force under contact without ever "
        "modifying the reference (a continuous pull-back corrupts the "
        "trajectory). Lead-reducing deltas (retreats) always pass. Costs one "
        "extra bus read per Cartesian command. <= 0 disables. Default: 80 "
        "(above normal full-speed tracking lag).",
    )
    p.add_argument(
        "--collision_margin_mm",
        type=float,
        default=COLLISION_MARGIN_MM,
        help="Collision gate: refuse any command whose IK solution brings the arm closer than this "
        "(mm) to itself or to its pedestal column (openarm_gripette_simu.collision_gate). Default: "
        "the gate's GATE_MARGIN (10 mm: the demonstrations never come closer than 17 mm). Moves that "
        "increase the clearance are always allowed. The server does not start with a margin its own home "
        "pose does not have (home is 17 mm clear).",
    )
    p.add_argument(
        "--collision_gate_latch_s",
        type=float,
        default=COLLISION_GATE_LATCH_S,
        help="Collision gate latch: when the gate has refused every command for this long (s; any "
        "accepted command restarts the timer), the arm latches as for the IK-jump watchdog: it "
        "holds and every command is refused ('motion frozen (collision gate latch ...)') until "
        "Reset; evaluate.py ends the episode. <= 0 disables the latch (refusals then just hold).",
    )
    p.add_argument(
        "--no_collision_gate",
        action="store_true",
        help="Run WITHOUT the collision gate. The IK-jump watchdog still catches branch flips, but "
        "nothing then stops a smooth IK solution driving the arm into its own column. Not a way to "
        "silence a gate that is firing.",
    )
    p.add_argument(
        "--camera_calib",
        type=str,
        default=None,
        help="Per-device hand-eye calibration JSON giving the control frame P in the "
        "depth-corrected <side>_dcam_left (openarm_gripette_model.control_frame.load_calibration "
        "format; its side must match --side). Default: control_frame.DEFAULT_OFFSET, the "
        "same on both sides (zero: P = the Orbbec IR-left optical centre, the SLAM frame). "
        "'none' = identity (P = <side>_dcam_left). Measure each Gripette on the arm "
        "(ChArUco) and pass its file here.",
    )
    p.add_argument(
        "--arm_joint_map",
        type=str,
        nargs="+",
        # Model arm joint i (names registry order) -> driver joint_{i+1}:
        # <side>_arm_pitch=joint_1 ... <side>_wrist_pitch=joint_7
        # (default_arm_joint_map(side)). The driver names and the order do not
        # change with the #42 rename.
        default=None,
        help="Map model joint names to LeRobot motor names (format: model_name=lerobot_name). "
        "Default: <side>_arm_pitch=joint_1 ... <side>_wrist_pitch=joint_7.",
    )
    return p.parse_args()


def build_collision_gate(args, side: str):
    """(joint_gate, setpoint_gate) of ArmServicer, or (None, None) when off or unavailable.

    The IK-jump watchdog catches the SOLVER flipping branch; it cannot catch a smooth run of
    well-conditioned solutions that walks the Gripette into the pedestal column the arm is bolted
    to (the sim evals' arm_collision failures). This gate refuses any IK solution closer than the
    margin to the arm itself or to its fixed base (ArmCollisionGate: self + body; no table: the
    server does not know the table height). A refused command is rolled back and the arm holds
    its last accepted pose; a move that increases the clearance of that pose is always
    allowed, so an arm that ended up inside the margin can leave it (rebot's bench gate pattern).

    setpoint_gate: the same check, SETPOINT_SLACK tighter, on every joint command before it is sent
    (the interpolator's steps between targets, and a Reset's whole path before it starts).
    """
    if args.no_collision_gate:
        logger.warning(
            "--no_collision_gate: the collision gate is OFF. The IK-jump watchdog still catches "
            "branch flips, but NOTHING stops a smooth IK solution driving the arm into its column.")
        return None, None
    if side != "r":
        # The gate's model (collision_gate.SIDE, retarget's table_grasp.xml) is the right arm.
        logger.error(
            "Collision gate UNAVAILABLE for the left arm (the gate model is the right arm only): "
            "running with the IK-jump watchdog only - nothing stops a smooth IK solution driving "
            "the arm into its column.")
        return None, None
    from openarm_gripette_simu.collision_gate import SETPOINT_SLACK, ArmCollisionGate
    margin = args.collision_margin_mm / 1000.0
    gate = ArmCollisionGate(margin=margin)
    at_home = gate.check(HOME_JOINTS_RAD)
    if at_home:
        raise SystemExit(f"REFUSING TO START: --collision_margin_mm {args.collision_margin_mm:g} refuses the arm's "
                         f"own home pose ({at_home}). Use a smaller margin (default {COLLISION_MARGIN_MM:.0f}).")
    logger.info(
        f"Collision gate armed: {args.collision_margin_mm:.0f} mm from the arm itself and its "
        f"pedestal. A command that would breach it is REFUSED and the arm holds its last good pose; "
        f"moves that increase clearance are always allowed. Refused for "
        f"{args.collision_gate_latch_s:.1f} s without a break: motion frozen until Reset.")
    return gate.as_joint_gate(), ArmCollisionGate(margin=max(margin - SETPOINT_SLACK, 0.0)).as_joint_gate()


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    args = parse_args()

    side = SIDE_PREFIX[args.side]
    joint_names = names.arm_joints(side)
    arm_joint_map = dict(item.split("=") for item in (args.arm_joint_map or default_arm_joint_map(side)))
    logger.info(f"Arm joint map (model → lerobot, side {args.side}): {arm_joint_map}")

    for sim_name in joint_names:
        if sim_name not in arm_joint_map:
            raise ValueError(f"Missing mapping for simulator joint '{sim_name}' in --arm_joint_map")

    # ---- Robot setup (arm only, no gripper on CAN) ----
    logger.info(f"Connecting to OpenArm on {args.can_port}, side={args.side}")
    robot_config = OpenArm7FollowerConfig(
        port=args.can_port,
        side=args.side,
        can_interface="socketcan",
        max_relative_target=args.max_relative_target,
        cameras={},  # no cameras on this driver — camera comes via Gripette's gRPC
    )
    if args.kp_scale != 1.0:
        robot_config.position_kp = [v * args.kp_scale for v in robot_config.position_kp]
        logger.info(
            f"Scaled MIT position_kp by {args.kp_scale}: {[round(v, 2) for v in robot_config.position_kp]}"
        )
    if args.kd_scale != 1.0:
        robot_config.position_kd = [v * args.kd_scale for v in robot_config.position_kd]
        logger.info(
            f"Scaled MIT position_kd by {args.kd_scale}: {[round(v, 2) for v in robot_config.position_kd]}"
        )
    robot = OpenArm7Follower(robot_config)

    # Startup ORDER matters: everything that can fail without the motors
    # (kinematics load, port bind) runs BEFORE robot.connect(), because
    # connect() -> configure() toggles torque on all 7 motors. Once connected,
    # every exit path goes through the torque-off + disconnect `finally`.

    # ---- Kinematics (same URDF as simulator, but with stricter orientation
    #      weight on real to keep the wrist locked through optical-axis
    #      translation; see --ik_orientation_weight in CLI help) ----
    logger.info(
        f"Loading kinematics (placo + URDF from openarm_gripette_model, side {args.side}), "
        f"frame-task weights pos={args.ik_position_weight} orient={args.ik_orientation_weight}"
    )
    # IK limits = the limits the driver itself clips every command to (robot.config.joint_limits,
    # set per side by OpenArm7Follower; deg, driver motor names), shrunk by driver_ik_limits'
    # margin: the IK never asks for a joint the driver would silently clip. The same function
    # limits the demonstrations' IK (grabette_simgen.arm_reach.driver_kinematics_kw).
    joint_limits = driver_ik_limits([robot.config.joint_limits[arm_joint_map[n]] for n in joint_names], side=side)
    kin = Kinematics(
        position_weight=args.ik_position_weight,
        orientation_weight=args.ik_orientation_weight,
        joint_limits=joint_limits,
        camera_calib=args.camera_calib,
        side=side,
    )
    logger.info(f"Model {kin.spec.model_dir}, control frame {kin.spec.control_frame}; "
                f"offset (hand-eye calibration): "
                f"{args.camera_calib or 'default (openarm_gripette_model.control_frame.DEFAULT_OFFSET)'}")
    logger.info("IK joint limits (deg, the driver's minus 3): "
                + ", ".join(f"{n} [{np.degrees(lo):.0f}, {np.degrees(hi):.0f}]" for n, lo, hi in joint_limits))
    logger.info("Kinematics loaded")

    joint_gate, setpoint_gate = build_collision_gate(args, side)

    # ---- gRPC server ----
    # SINGLE-INSTANCE GUARD. gRPC enables SO_REUSEPORT by default on Linux, so a
    # SECOND server binds the same port WITHOUT any error — and two instances of
    # this process each run their own interpolator/integrator while writing to
    # the same CAN bus and motors. They fight, and the arm shakes violently
    # (observed on the real robot 2026-07-28: two servers on :50052, 17:02-17:04).
    # Disabling so_reuseport makes the second bind FAIL, and we check the return
    # value (add_insecure_port returns 0 on failure) instead of ignoring it.
    # The bind happens BEFORE robot.connect(): a second instance must refuse
    # without touching the motors (connect toggles torque on the first
    # instance's arm). The servicer is registered later, before start().
    start_time = time.monotonic()
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=4),
                         options=[("grpc.so_reuseport", 0)])
    # grpcio signals a failed bind either by returning 0 (older) or by raising
    # RuntimeError (current) — handle both so the refusal is always explained.
    try:
        _bound = server.add_insecure_port(f"[::]:{args.arm_port}")
    except RuntimeError:
        _bound = 0
    if _bound == 0:
        raise SystemExit(
            f"REFUSING TO START: port {args.arm_port} is already in use — another "
            f"arm server is almost certainly running and driving the motors.\n"
            f"Two servers on one arm each hold their own target and fight, which "
            f"shakes the arm violently.\n"
            f"Check with:  ss -tlnp | grep {args.arm_port}   and   "
            f"pgrep -af grpc_server_real\n"
            f"Stop the existing one before starting this."
        )

    # calibrate=False: the server never modifies calibration. If the firmware
    # zeros or the calibration file need updating, run `lerobot-calibrate`
    # explicitly before starting the server.
    robot.connect(calibrate=False)
    logger.info("Robot connected (7-DOF arm, gripper is external)")

    arm_iface = ArmInterface(robot, arm_joint_map, joint_names)
    servicer = None
    # Everything after connect() is inside this try, so a failure in servicer
    # init or server start still disables torque and disconnects the bus.
    try:
        servicer = ArmServicer(
            arm_iface,
            kin,
            HOME_JOINTS_RAD,
            start_time,
            interp_hz=args.interp_hz,
            interp_alpha=args.interp_alpha,
            max_ik_jump_deg=args.max_ik_jump_deg,
            max_ik_jump_violations=args.max_ik_jump_violations,
            max_target_lead_mm=args.max_target_lead_mm,
            joint_gate=joint_gate,
            setpoint_gate=setpoint_gate,
            gate_latch_s=args.collision_gate_latch_s,
            interp_mode=args.interp_mode,
            motor_vel_ff=args.motor_vel_ff,
        )
        arm_pb2_grpc.add_ArmServiceServicer_to_server(servicer, server)
        server.start()
        logger.info(f"ArmService listening on port {args.arm_port}")
        logger.info("Press Ctrl+C to stop")

        try:
            server.wait_for_termination()
        except KeyboardInterrupt:
            logger.info("Shutting down...")
    finally:
        server.stop(grace=2.0)
        if servicer is not None:
            servicer.stop()
        # Belt and braces: explicit double-pass torque disable BEFORE
        # disconnect. robot.disconnect() also disables, but with single
        # fire-and-forget frames per motor — one lost frame leaves that motor
        # powered and holding (seen on joint_7/wrist_pitch). The arm FALLS.
        try:
            arm_iface.set_torque(False)
            logger.info("Torque disabled on all motors (double-pass).")
        except Exception as e:
            logger.error(f"Explicit torque disable failed: {e} — check the arm, some motors may still be powered!")
        robot.disconnect()
        logger.info("Robot disconnected. Goodbye.")


if __name__ == "__main__":
    main()
