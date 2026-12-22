"""GT-delta replay: stream a recorded episode's actions through the arm, NO model.

The decisive data↔deployment frame test. The converted dataset's actions are
camera-local deltas; the arm server integrates them in its CONTROL_FRAME. If
the recorded frame and the control frame agree, replaying an episode's actions
reproduces the demo's motion *shape* relative to the arm's start pose — a
coherent reach + close (and, with the object placed as in the demo relative to
the gripper, an actual grasp). If instead the arm veers off in a consistently
skewed direction, the control frame / axis convention does not match the data
— a deployment-transform bug, isolated from the policy entirely.

Protocol:
  1. Pick a KEPT episode from the converted (…_cartesian) dataset.
  2. Place the object roughly where that demo had it relative to the gripper
     start pose (watch the episode video to see).
  3. Run this script; watch the motion. Same shape as the demo video → frames
     agree (a policy miss is then precision/coverage, not transforms). Skewed
     direction → fix the control frame before blaming the policy.

Uses the SAME gRPC calls as evaluate.py (SendCartesianDelta / SendMotorCommand),
so it exercises the exact integration path the policy runs through.

Usage:
  uv run --extra eval python examples/replay_episode.py \\
      --dataset_repo_id <user>/<dataset>_cartesian --episode 0 \\
      --arm_addr localhost:50052 --gripper_addr localhost:50051

  # Bimanual (22D, <arm>_dx ... actions): one NAME=HOST:PORT per arm, as in
  # evaluate.py; --home_joints concatenates every arm's joints in action order.
  uv run --extra eval python examples/replay_episode.py \\
      --dataset_repo_id local/open-grey-bottle-norm_graspproj --dataset_root <root> --episode 0 \\
      --arm_addr left=localhost:50053 right=localhost:50052 \\
      --gripper_addr left=<ip>:50051 right=<ip>:50051 \\
      --home_joints <7 left> <7 right> --fps 30
"""

import argparse
import logging
import time
from functools import partial

import grpc
import numpy as np

from evaluate import LiftCollisionCheck, lift_then_reset, per_arm_addrs
from grabette_dataset_tools.grasp_projection import GraspProjection, clamp_to_command_limits
from lerobot.datasets import LeRobotDataset

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)


def parse_args():
    p = argparse.ArgumentParser(description="Replay a recorded episode's delta actions on the arm (no model)")
    p.add_argument("--dataset_repo_id", required=True, help="CONVERTED (11D delta) dataset")
    p.add_argument("--dataset_root", default=None, help="Local dataset root (else HF cache/Hub)")
    p.add_argument("--episode", type=int, default=0, help="Episode index to replay")
    p.add_argument("--arm_addr", type=str, nargs="+", default=["localhost:50052"],
                   help="ArmService gRPC address. A bimanual dataset takes one NAME=HOST:PORT "
                        "per arm, NAME being the arm's action prefix (e.g. "
                        "left=localhost:50052 right=localhost:50053), as evaluate.py.")
    p.add_argument("--gripper_addr", type=str, nargs="+", default=["localhost:50051"],
                   help="GripperService gRPC address; NAME=HOST:PORT per arm for a "
                        "bimanual dataset, as --arm_addr.")
    p.add_argument("--home_joints", type=float, nargs="+", default=None, metavar="RAD",
                   help="Start joint configuration (rad), passed to the arm server's Reset, "
                        "as evaluate.py. Default: the server's built-in home. Bimanual: "
                        "every arm's joints, concatenated in the dataset's action order.")
    p.add_argument("--home_lift", type=float, default=0.05, metavar="M",
                   help="Lift the gripper straight up by this much (m) before the Reset, "
                        "when the URDF shows no new collision along the way, as evaluate.py. "
                        "0 = no lift.")
    p.add_argument("--grasp_projection", choices=["auto", "on", "off"], default="auto",
                   help="Decode the last two action channels from (strategy, closure) to "
                        "joint angles before sending, as evaluate.py. 'auto' = on when the "
                        "dataset names them so (closure / <arm>_closure).")
    p.add_argument("--fps", type=float, default=50.0,
                   help="Playback rate. Dataset native is 50; use e.g. 25 for a slower, safer replay "
                        "(same trajectory, half speed).")
    p.add_argument("--max_steps", type=int, default=None, help="Stop after N steps (default: full episode)")
    p.add_argument("--no_reset", action="store_true", help="Skip arm_stub.Reset() before replaying")
    return p.parse_args()


def main():
    args = parse_args()

    ds = LeRobotDataset(args.dataset_repo_id, root=args.dataset_root, episodes=[args.episode])
    hf = ds.hf_dataset.select_columns(["action"])
    actions = np.stack([np.asarray(a, dtype=np.float32) for a in hf["action"]])
    names = ds.meta.features["action"].get("names") or []
    arms = [n.removesuffix("_dx") for n in names if n.endswith("_dx")] or None
    n_arms = len(arms) if arms else 1
    if actions.shape[1] != 11 * n_arms:
        raise SystemExit(f"Expected {11 * n_arms}D delta actions, got {actions.shape[1]}D — "
                         f"point this at the CONVERTED (…_cartesian) dataset.")
    if args.home_joints is not None and len(args.home_joints) % n_arms:
        raise SystemExit(f"--home_joints: {len(args.home_joints)} values for {n_arms} arm(s)")
    homes = (np.split(np.asarray(args.home_joints), n_arms) if args.home_joints is not None
             else [None] * n_arms)
    actions = actions.reshape(len(actions), n_arms, 11)
    n = len(actions) if args.max_steps is None else min(len(actions), args.max_steps)
    logger.info(f"Episode {args.episode}: {len(actions)} steps (replaying {n} at {args.fps:.0f} fps)"
                + (f", arms {arms}" if arms else ""))
    for i in range(n_arms):
        dpos = np.linalg.norm(actions[:, i, :3], axis=1) * 1000
        logger.info(f"  {arms[i] + ' ' if arms else ''}|Δpos| mean {dpos.mean():.1f} mm  max {dpos.max():.1f} mm")

    projected = (args.grasp_projection == "on" or args.grasp_projection == "auto"
                 and any(n.endswith("closure") for n in names))
    logger.info(f"Gripper channels: {'grasp projection' if projected else 'raw joint angles'}")
    gp = GraspProjection() if projected else None

    def gripper_goals(a):
        if gp is None:
            return float(a[9]), float(a[10])
        return clamp_to_command_limits(*gp.decode(float(a[9]), float(a[10])))[:2]

    from openarm_gripette_simu.proto import arm_pb2, arm_pb2_grpc, gripper_pb2, gripper_pb2_grpc
    arm_stubs = [arm_pb2_grpc.ArmServiceStub(grpc.insecure_channel(a))
                 for a in per_arm_addrs(args.arm_addr, arms, "--arm_addr")]
    gripper_stubs = [gripper_pb2_grpc.GripperServiceStub(grpc.insecure_channel(a))
                     for a in per_arm_addrs(args.gripper_addr, arms, "--gripper_addr")]

    if not args.no_reset:
        lift_check = LiftCollisionCheck.for_arms(arm_stubs, arm_pb2, arms, args.home_lift)
        for i, (arm_stub, home) in enumerate(zip(arm_stubs, homes)):
            resp = lift_then_reset(arm_stub, arm_pb2, None if home is None else home.tolist(),
                                   args.home_lift, args.fps,
                                   partial(lift_check, i) if lift_check else None)
            if not resp.success:
                raise SystemExit(f"Reset failed: {resp.error}")

    # Start the gripper at the episode's first commanded opening (in-distribution start).
    for gripper_stub, a in zip(gripper_stubs, actions[0]):
        g1, g2 = gripper_goals(a)
        gripper_stub.SendMotorCommand(gripper_pb2.MotorCommand(motor1_goal=g1, motor2_goal=g2))
    time.sleep(0.5)

    input(f"Place the object as in episode {args.episode}'s video, then press Enter to replay...")

    dt = 1.0 / args.fps
    n_fail, first_fail = 0, None
    for t in range(n):
        loop_start = time.perf_counter()
        for i, (arm_stub, gripper_stub, a) in enumerate(zip(arm_stubs, gripper_stubs, actions[t])):
            # Exact same calls as evaluate.py's inference loop — but CHECK the
            # response: the server reports IK failures / workspace-limit rejections
            # per command, which is how a replay "stops early" (arm freezes while
            # deltas keep integrating toward an unreachable target).
            resp = arm_stub.SendCartesianDelta(arm_pb2.CartesianDelta(
                dx=float(a[0]), dy=float(a[1]), dz=float(a[2]), dr6d=a[3:9].tolist()))
            if not resp.success:
                n_fail += 1
                if first_fail is None:
                    first_fail = t
                    logger.warning(f"  step {t}: {arms[i] + ' ' if arms else ''}arm REJECTED delta: {resp.error}")
            g1, g2 = gripper_goals(a)
            gripper_stub.SendMotorCommand(gripper_pb2.MotorCommand(motor1_goal=g1, motor2_goal=g2))
            if t % 25 == 0:
                logger.info(f"  step {t:4d}/{n}  {arms[i] + ' ' if arms else ''}"
                            f"|Δpos| {np.linalg.norm(a[:3]) * 1000:5.1f} mm  gripper ({g1:+.2f}, {g2:+.2f})"
                            + (f"  [{n_fail} rejected]" if n_fail else ""))
        time.sleep(max(0.0, dt - (time.perf_counter() - loop_start)))

    if n_fail:
        logger.warning(f"Arm rejected {n_fail}/{n} deltas (first at step {first_fail}). "
                       f"The demo motion exits the arm's reachable envelope from this start "
                       f"pose (joint limits / workspace) — try a different start pose, or "
                       f"accept that this demo's full extent isn't reachable.")
    logger.info("Replay done. Same motion shape as the demo video → frames agree. "
                "Consistently skewed direction → control-frame/axis mismatch.")


if __name__ == "__main__":
    main()
