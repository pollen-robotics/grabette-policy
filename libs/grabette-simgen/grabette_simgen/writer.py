"""Clean-schema LeRobot writer: EpisodeRecords -> a dataset entering the real pipeline at "clean"."""
import json
from pathlib import Path
from typing import Iterable

import numpy as np
from lerobot.configs import RGBEncoderConfig
from lerobot.datasets import LeRobotDataset

from .episode import EpisodeRecord
from .frames import T_to_pose, pose_from_root, reanchor
from .spec import TaskSpec

IMG_HEIGHT, IMG_WIDTH = 720, 960
FPS = 30
# Frames are streamed to the video encoder (LeRobot `streaming_encoding`) instead of the
# default PNG round trip (each frame written as PNG, decoded back, encoded): the PNG zlib
# cost grows with image detail and was most of the Task 11a "new look" slowdown (profile in
# the task-11a report). The streaming encoder DROPS a frame when its queue is full for 0.1 s;
# a whole episode is fed at once here, so the queue holds any episode (frames are copied:
# up to ~0.6 GB per 10 s episode at 960x720). With `generate --workers N` the parent also
# holds up to N + 1 finished records ahead (~0.6-0.8 GB each): expect a parent RSS of a few
# GB at N = 2-4.
ENCODER_QUEUE_FRAMES = 100_000


def clean_features(with_arm: bool) -> dict:
    """Feature spec identical to the real clean `meta/info.json` (LeRobot adds the index columns)."""
    feats = {
        "observation.images.cam0": {
            "dtype": "video",
            "shape": (3, IMG_HEIGHT, IMG_WIDTH),
            "names": ["channels", "height", "width"],
        },
        "action": {
            "dtype": "float32",
            "shape": (8,),
            "names": ["x", "y", "z", "ax", "ay", "az", "proximal", "distal"],
        },
        "is_lost": {"dtype": "float32", "shape": (1,), "names": ["right_is_lost"]},
        "observation.state": {"dtype": "float32", "shape": (2,), "names": ["proximal", "distal"]},
    }
    if with_arm:
        feats["observation.arm_joints"] = {
            "dtype": "float32", "shape": (7,),
            "names": [f"joint{i + 1}" for i in range(7)],
        }
    return feats


def sim_grip_to_real(grip_q) -> np.ndarray:
    """(N,2) sim [proximal, distal] qpos -> real clean-data convention.

    Real (gripette `config.settings`, robot frame): 0 = open, POSITIVE = closing, for
    both joints (clean data: proximal in [0.07, 1.56], distal in [-0.005, 1.30]).
    Sim (every simgen floating scene, rig.SCENES): `proximal` range [-pi/2, 0] closes
    toward NEGATIVE, so it is negated; `distal` range [0, pi/2] already closes toward
    POSITIVE, so it is kept. Both are 0 when open, so no offset. The distal sign was
    confirmed from the sim itself: during a successful grasp sim distal is >0 (see the
    task-7 report). The aruco-cube-frame URDF (the dcam_left scene's source) closes
    its proximal toward POSITIVE like the real data; gen_floating_scene.py flips that
    hinge to keep this sim convention, and tests/test_rig.py pins scene vs URDF:
    the URDF chain at sim_grip_to_real(q) == the scene at q.
    """
    q = np.asarray(grip_q, dtype=float)
    return np.stack([-q[:, 0], q[:, 1]], axis=1)


# (N,2) real [proximal, distal] -> sim qpos. The map above (negate proximal, keep
# distal) is an involution, so it is its own inverse; named for the call sites.
real_grip_to_sim = sim_grip_to_real


def dataset_poses(T_root, t_off, rotvec_deg) -> np.ndarray:
    """(N,4,4) scene-root poses of one episode -> (N,6) clean-data [pos, rotvec] rows
    (float64): moved into the dataset pose frame by the pose-origin correction
    (t_off, rotvec_deg; `frames.pose_from_root`), then re-anchored. Inverse of
    grounding.root_poses_L."""
    return np.stack([np.concatenate(T_to_pose(T))
                     for T in reanchor(pose_from_root(T_root, t_off, rotvec_deg))])


def write_dataset(records: Iterable[EpisodeRecord], out_dir: Path, repo_id: str, task: str,
                  spec: TaskSpec, embodiment: str, failures: dict | None = None) -> Path:
    """Write `records` (consumed lazily, one episode at a time) as a clean-schema dataset.

    `failures` (optional, may be mutated by a generator feeding `records`) is
    recorded in meta/simgen.json after all records are consumed.
    """
    out_dir = Path(out_dir)
    ds = None
    seeds, per_episode, pose_frames, offsets, rotvecs = [], [], set(), set(), set()
    for rec in records:
        if ds is None:
            ds = LeRobotDataset.create(
                repo_id=repo_id, fps=FPS, features=clean_features(rec.arm_q is not None),
                root=out_dir, robot_type="grabette", use_videos=True,
                rgb_encoder=RGBEncoderConfig(vcodec="h264"),
                streaming_encoding=True, encoder_queue_maxsize=ENCODER_QUEUE_FRAMES,
            )
        if not rec.images:
            raise ValueError("record has no images; render the episode before writing")
        n = len(rec.images)
        # poses of the rig's pose frame (rec.meta["pose_frame"]), the frame the real
        # data's poses are in: the root body's, moved by the pose-origin correction
        offset = tuple(rec.meta.get("pose_origin_offset_m", (0.0, 0.0, 0.0)))
        rotvec = tuple(rec.meta.get("pose_origin_rotvec_deg", (0.0, 0.0, 0.0)))
        pos_rv = dataset_poses(rec.T_world_root, offset, rotvec)
        grip = sim_grip_to_real(rec.grip_q)
        state = np.concatenate([pos_rv, grip], axis=1).astype(np.float32)   # pose + grip per frame
        action = state            # clean stage: action[t] = [pose[t], grip[t]] (no shift)
        for t in range(n):
            frame = {
                "task": task,
                "observation.images.cam0": rec.images[t],
                "action": action[t],
                "is_lost": np.zeros(1, dtype=np.float32),
                "observation.state": grip[t].astype(np.float32),
            }
            if rec.arm_q is not None:
                frame["observation.arm_joints"] = np.asarray(rec.arm_q[t], dtype=np.float32)
            ds.add_frame(frame)
        ds.save_episode()
        seeds.append(int(rec.seed))
        per_episode.append(rec.meta)
        pose_frames.add(rec.meta.get("pose_frame"))
        offsets.add(offset)
        rotvecs.add(rotvec)
    if ds is None:
        raise ValueError("no episodes to write")
    ds.finalize()
    # Task 24: each episode's OpenArm placement (runner, spec arm_reachable), when searched
    arm = [m.get("arm_placement") for m in per_episode]
    arm = {"arm_placement": arm} if any(a is not None for a in arm) else {}
    (out_dir / "meta" / "simgen.json").write_text(json.dumps({
        "spec_hash": spec.spec_hash(),
        "task": spec.name,
        "language": task,
        "embodiment": embodiment,
        "pose_frame": pose_frames.pop() if len(pose_frames) == 1 else sorted(map(str, pose_frames)),
        "pose_origin_offset_m": list(offsets.pop()) if len(offsets) == 1 else sorted(map(list, offsets)),
        "pose_origin_rotvec_deg": list(rotvecs.pop()) if len(rotvecs) == 1 else sorted(map(list, rotvecs)),
        "seeds": seeds,
        "randomization": [m.get("randomization") for m in per_episode],
        "failures": failures or {},
        **arm,
    }, indent=2, default=_json_default) + "\n")
    return out_dir


def _json_default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(f"not JSON serializable: {type(o)}")
