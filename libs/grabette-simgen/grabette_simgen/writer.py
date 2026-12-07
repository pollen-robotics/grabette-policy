"""Clean-schema LeRobot writer: EpisodeRecords -> a dataset entering the real pipeline at "clean"."""
import json
from pathlib import Path
from typing import Iterable

import numpy as np
from lerobot.configs import RGBEncoderConfig
from lerobot.datasets import LeRobotDataset

from .episode import EpisodeRecord
from .frames import (ACTION_FRAMES, T_to_pose, camera_in_pose_frame, camera_rows_from_pose_rows,
                     pose_from_root, reanchor)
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


def dataset_poses(T_root, t_off, rotvec_deg, T_pose_cam=None) -> np.ndarray:
    """(N,4,4) scene-root poses of one episode -> (N,6) clean-data [pos, rotvec] rows
    (float64): moved into the dataset pose frame by the pose-origin correction
    (t_off, rotvec_deg; `frames.pose_from_root`), then re-anchored. Inverse of
    grounding.root_poses_L. T_pose_cam (Task 28): None = the pose frame P (default); else
    Y = T_P_cam, the rows are the wrist camera's (action frame "camera",
    frames.camera_rows_from_pose_rows)."""
    rows = np.stack([np.concatenate(T_to_pose(T))
                     for T in reanchor(pose_from_root(T_root, t_off, rotvec_deg))])
    return rows if T_pose_cam is None else camera_rows_from_pose_rows(rows, T_pose_cam)


def _camera_Y(meta: dict) -> np.ndarray:
    """Y = T_P_cam of a record / dataset meta (its rig pose frame and pose-origin correction)."""
    from .rig import SCENES
    return camera_in_pose_frame(SCENES[meta["pose_frame"]],
                                tuple(meta.get("pose_origin_offset_m", (0.0, 0.0, 0.0))),
                                tuple(meta.get("pose_origin_rotvec_deg", (0.0, 0.0, 0.0))))


def action_frame_of(simgen_meta: dict) -> str:
    """A simgen dataset's action frame (meta/simgen.json "action_frame"; absent = "P", every
    dataset written before Task 28)."""
    f = simgen_meta.get("action_frame", "P")
    if f not in ACTION_FRAMES:
        raise ValueError(f"unknown action_frame {f!r} (known: {ACTION_FRAMES})")
    return f


def write_dataset(records: Iterable[EpisodeRecord], out_dir: Path, repo_id: str, task: str,
                  spec: TaskSpec, embodiment: str, failures: dict | None = None,
                  action_frame: str = "P") -> Path:
    """Write `records` (consumed lazily, one episode at a time) as a clean-schema dataset.

    `failures` (optional, may be mutated by a generator feeding `records`) is
    recorded in meta/simgen.json after all records are consumed. action_frame (Task 28):
    the frame of the pose channels, "P" (the rig's pose frame, default) or "camera"
    (frames.ACTION_FRAMES), recorded in meta/simgen.json.
    """
    if action_frame not in ACTION_FRAMES:
        raise ValueError(f"unknown action_frame {action_frame!r} (known: {ACTION_FRAMES})")
    out_dir = Path(out_dir)
    ds = None
    seeds, per_episode, pose_frames, offsets, rotvecs, tags = [], [], set(), set(), set(), set()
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
        Y = _camera_Y(rec.meta) if action_frame == "camera" else None
        pos_rv = dataset_poses(rec.T_world_root, offset, rotvec, Y)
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
        tags.add(rec.meta.get("pose_frame_tag"))
    if ds is None:
        raise ValueError("no episodes to write")
    ds.finalize()
    # Task 24: each episode's OpenArm placement (runner, spec arm_reachable), when searched
    arm = [m.get("arm_placement") for m in per_episode]
    arm = {"arm_placement": arm} if any(a is not None for a in arm) else {}
    if action_frame == "camera" and max(len(pose_frames), len(offsets), len(rotvecs)) > 1:
        raise ValueError("action frame camera: episodes disagree on the pose frame or its correction")
    (out_dir / "meta" / "simgen.json").write_text(json.dumps({
        "spec_hash": spec.spec_hash(),
        "task": spec.name,
        "language": task,
        "embodiment": embodiment,
        "pose_frame": pose_frames.pop() if len(pose_frames) == 1 else sorted(map(str, pose_frames)),
        "pose_origin_offset_m": list(offsets.pop()) if len(offsets) == 1 else sorted(map(list, offsets)),
        "pose_origin_rotvec_deg": list(rotvecs.pop()) if len(rotvecs) == 1 else sorted(map(list, rotvecs)),
        **_action_frame_meta(action_frame, per_episode[0]),   # camera: one Y (checked above)
        "seeds": seeds,
        "randomization": [m.get("randomization") for m in per_episode],
        "failures": failures or {},
        **arm,
    }, indent=2, default=_json_default) + "\n")
    if action_frame == "P" and len(tags) == 1 and None not in tags:
        # the pose channels are the rig's pose frame (rig.POSE_FRAME_TAG: "P" for dcam_left,
        # "cad_oak_l" for oak_l): #42 N2's sidecar, read by openarm_gripette_simu (replay_dataset,
        # pose_frames.dataset_pose_frame). Mixed, unknown or assumed rigs: no tag (never guessed).
        from openarm_gripette_simu.pose_frames import write_pose_frame
        write_pose_frame(out_dir, tags.pop())
    return out_dir


def _action_frame_meta(action_frame: str, meta: dict) -> dict:
    """meta/simgen.json fields of the action frame: its name and, for "camera", Y = T_P_cam."""
    if action_frame == "P":
        return {"action_frame": "P"}
    return {"action_frame": action_frame, "camera_in_pose_frame": _camera_Y(meta).tolist()}


def reframe_dataset(src: Path, dst: Path, action_frame: str, repo_id: str) -> dict:
    """Task 28: copy the simgen dataset `src` (any stage whose `action` is the clean layout
    [re-anchored pose of P (6), gripper (2)], e.g. the generated raw one) to `dst` with its
    pose channels moved to `action_frame` (frames.camera_rows_from_pose_rows: the map the
    writer applies, so dst = generating with that action frame, up to float32 rounding of the
    stored P rows). Everything else is copied unchanged (videos, gripper, state, meta); the
    numeric stats.json is recomputed (lerobot recompute_stats, as grasp_projection_convert);
    meta/simgen.json gets the action frame. Returns {episodes, frames, max_abs_change}."""
    import shutil

    import pyarrow as pa
    import pyarrow.parquet as pq

    src, dst = Path(src), Path(dst)
    if action_frame != "camera":
        raise ValueError(f"reframe to {action_frame!r}: only P -> camera is implemented")
    if dst.exists():
        raise FileExistsError(dst)
    sj_path = src / "meta" / "simgen.json"
    sj = json.loads(sj_path.read_text())
    if action_frame_of(sj) != "P":
        raise ValueError(f"{src}: action frame is {sj['action_frame']!r}, expected 'P'")
    # write_dataset lists the values when its episodes disagree: one Y per dataset is required
    if not isinstance(sj["pose_frame"], str) or any(
            isinstance(v, list) for k in ("pose_origin_offset_m", "pose_origin_rotvec_deg")
            for v in sj.get(k, [])):
        raise ValueError(f"{src}: episodes disagree on the pose frame or its correction")
    Y = _camera_Y(sj)
    shutil.copytree(src, dst, symlinks=False)
    from openarm_gripette_simu.pose_frames import POSE_FRAME_FILE
    (dst / POSE_FRAME_FILE).unlink(missing_ok=True)     # its poses are the camera's, not P (#42 N2 tag)
    from lerobot.datasets import LeRobotDataset         # opened BEFORE the rewrite (see
    ds = LeRobotDataset(repo_id=repo_id, root=dst)      # grasp_projection_convert.convert_dataset)
    n_frames, eps, change = 0, set(), 0.0
    for pf in sorted((dst / "data").rglob("*.parquet")):
        table = pq.read_table(pf)
        a = np.array(table.column("action").to_pylist(), dtype=np.float32)
        new = a.copy()
        new[:, :6] = camera_rows_from_pose_rows(a[:, :6].astype(np.float64), Y).astype(np.float32)
        change = max(change, float(np.abs(new - a).max()))
        cols = {c: (pa.array(new.tolist(), type=pa.list_(pa.float32())) if c == "action" else table.column(c))
                for c in table.column_names}
        pq.write_table(pa.table(cols), pf)
        n_frames += len(a)
        eps.update(int(e) for e in table.column("episode_index").to_pylist())
    from lerobot.datasets.dataset_tools import recompute_stats
    recompute_stats(ds, skip_image_video=True)
    out = {}
    for k, v in sj.items():                             # the action frame next to the rig fields
        if k == "action_frame":
            continue
        if k == "seeds":
            out.update(_action_frame_meta(action_frame, sj))
        out[k] = v
    (dst / "meta" / "simgen.json").write_text(json.dumps(out, indent=2, default=_json_default) + "\n")
    return {"episodes": len(eps), "frames": n_frames, "max_abs_change": change}


def _json_default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(f"not JSON serializable: {type(o)}")
