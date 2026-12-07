"""Which frame a free-floating Grabette pose (scene root / dataset action) is in.

The free-floating Grabette scene (scenes/grabette_grasp.xml) records the pose
of its root body, and the grasp generator places that root relative to the
cube. The root frame changed with the 2026-12-03 export (task N2):

  * "cad_oak_l": the OAK-era scene, rooted at the CAD oak_l of the old
    grabette_right model. Every sim dataset recorded before N2 is in it.
  * "P"        : rooted at the control pose P = r_dcam_left . T_dcamleft_P
    (openarm_gripette_model.control_frame), the pose the arm servers command.
    Datasets recorded since N2 are in it (CURRENT_POSE_FRAME).

The cube position at grasp ("the cube sits mid-V in the open pocket") is a
fixed point of the gripper, so its coordinates depend on that frame. The
validated value is the cad_oak_l one (0.0027, 0.05123, 0.090): mid-V,
10/10 grasps over a 0.075-0.116 depth sweep. The P value is THE SAME POINT,
re-expressed through the gripper body grip_r, whose pose in each root is read
from the two generated scenes (pinned below; test_pose_frames checks the
current scene still matches).

A dataset carries its frame in POSE_FRAME_FILE (written by
collect_grasp_dataset since N2); `dataset_pose_frame` reads it. A dataset
without it predates N2: callers must say so explicitly (no silent guess).
"""

import json
from pathlib import Path

import numpy as np

CURRENT_POSE_FRAME = "P"
POSE_FRAMES = ("cad_oak_l", "P")
# Sidecar written next to the LeRobot metadata (meta/info.json).
POSE_FRAME_FILE = "meta/pose_frame.json"

# grip_r (the Grabette body) in each scene root: pos (m), quat (w, x, y, z),
# verbatim from the generated grabette_grasp.xml.
#   cad_oak_l: OAK-era scene (65cbbe8), grabette_right model of the grabette repo.
#   P        : N2 scene (r_grabette export 2026-12-03, root = P).
GRIP_IN_ROOT = {
    "cad_oak_l": ((0.0373486, 0.0298246, 0.025667), (0.7071068, 0.7071068, 0.0, 0.0)),
    "P": ((0.04923755, 0.03582481, 0.03732955), (0.6998579, 0.7142228, 0.00903975, 0.001721563)),
}
# The validated grasp point, in the frame it was tuned in.
_CUBE_IN_CAD_OAK_L = np.array([0.0027, 0.05123, 0.090])


def _rot(q):
    w, x, y, z = np.asarray(q, dtype=float) / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def _root_to_root(src: str, dst: str) -> np.ndarray:
    """4x4 T_dst_src through grip_r: T_dst_grip . T_src_grip^-1."""
    def T(frame):
        p, q = GRIP_IN_ROOT[frame]
        M = np.eye(4)
        M[:3, :3], M[:3, 3] = _rot(q), p
        return M
    return T(dst) @ np.linalg.inv(T(src))


def _check(frame: str) -> str:
    if frame not in POSE_FRAMES:
        raise ValueError(f"unknown pose frame {frame!r}; known: {POSE_FRAMES}")
    return frame


def grasp_offset(frame: str) -> np.ndarray:
    """Cube centre at grasp, in the Grabette root frame `frame` (m)."""
    T = _root_to_root("cad_oak_l", _check(frame))
    return T[:3, :3] @ _CUBE_IN_CAD_OAK_L + T[:3, 3]


def finger_axis(frame: str) -> np.ndarray:
    """The gripper's finger-pointing axis (the OAK-era root's +Z, straight
    down at a vertical top grasp, the axis the trajectory and the eval tilt
    log were defined with), expressed in root frame `frame`."""
    return _root_to_root("cad_oak_l", _check(frame))[:3, :3] @ np.array([0.0, 0.0, 1.0])


def gripper_down_quat(frame: str) -> np.ndarray:
    """Root orientation (w, x, y, z, world) that points the fingers straight
    down, for a scene rooted at `frame`: the OAK-era (0, 1, 0, 0), i.e. 180 deg
    about world +X, composed with `frame`'s orientation in the OAK-era root
    (world_R_frame = world_R_oak . R_oak_frame), so the gripper ends up
    physically where the trajectory was tuned."""
    R = _rot((0.0, 1.0, 0.0, 0.0)) @ _root_to_root(_check(frame), "cad_oak_l")[:3, :3]
    return _quat(R)


def _quat(R):
    """Rotation matrix -> unit quaternion (w, x, y, z), largest component
    positive (Shepperd: divide by the largest of w, x, y, z, so it stays exact
    near 180 deg; 180 deg about x gives exactly (0, 1, 0, 0))."""
    t = np.trace(R)
    d = np.array([t, R[0, 0], R[1, 1], R[2, 2]])
    k = int(np.argmax(d))
    if k == 0:
        w = np.sqrt(1.0 + t) / 2.0
        q = [w, (R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w),
             (R[1, 0] - R[0, 1]) / (4 * w)]
    else:
        i, j, m = (k - 1, k % 3, (k + 1) % 3)
        s = np.sqrt(1.0 + R[i, i] - R[j, j] - R[m, m]) / 2.0
        v = np.zeros(3)
        v[i], v[j], v[m] = s, (R[j, i] + R[i, j]) / (4 * s), (R[m, i] + R[i, m]) / (4 * s)
        q = [(R[m, j] - R[j, m]) / (4 * s), *v]
    q = np.array(q)
    return q / np.linalg.norm(q)


def to_current_frame(T_world_root: np.ndarray, frame: str) -> np.ndarray:
    """A 4x4 root pose recorded in `frame` -> the pose of the CURRENT root
    (P) of the same physical gripper: T_world_root . T_frame_P."""
    return T_world_root @ _root_to_root(CURRENT_POSE_FRAME, _check(frame))


def delta_to_current_frame(d: np.ndarray, frame: str) -> np.ndarray:
    """A 4x4 BODY-LOCAL delta of a pose in `frame` -> the body-local delta of
    the CURRENT pose frame (P) that moves the same physical gripper:
    dC = T_P_X . d . T_X_P (X = `frame`; simgen's simeval_openarm does the same
    per rig). `frame` == P returns `d` itself (no arithmetic, bit-identical)."""
    if _check(frame) == CURRENT_POSE_FRAME:
        return d
    T_X_P = _root_to_root(CURRENT_POSE_FRAME, frame)
    return np.linalg.inv(T_X_P) @ d @ T_X_P


def from_current_frame(T_world_P: np.ndarray, frame: str) -> np.ndarray:
    """The inverse of to_current_frame: a 4x4 pose of P -> the pose of `frame`
    on the same physical gripper, T_world_P . T_P_X. P returns the input."""
    if _check(frame) == CURRENT_POSE_FRAME:
        return T_world_P
    return T_world_P @ np.linalg.inv(_root_to_root(CURRENT_POSE_FRAME, frame))


def dataset_pose_frame(root, override: str | None = None) -> str:
    """The pose frame of the dataset at `root` (from POSE_FRAME_FILE).

    `override` is for datasets that predate the tag (always "cad_oak_l" for
    those); it must agree with the tag when both exist. No tag and no override
    raises: the frame is never guessed."""
    f = Path(root) / POSE_FRAME_FILE
    tagged = json.loads(f.read_text())["pose_frame"] if f.exists() else None
    if tagged is not None:
        _check(tagged)
        if override is not None and override != tagged:
            raise ValueError(f"--pose_frame {override!r} contradicts the dataset's "
                             f"{POSE_FRAME_FILE} ({tagged!r})")
        return tagged
    if override is None:
        if (Path(root) / "meta" / "simgen.json").exists():
            # a grabette-simgen dataset: its poses are its RIG's pose frame (#42 S1), not OAK-era
            raise ValueError(
                f"simgen dataset at {root} has no {POSE_FRAME_FILE}: its poses are in its rig's "
                "pose frame (meta/simgen.json pose_frame: dcam_left -> P, oak_l -> cad_oak_l). Tag it "
                "with libs/grabette-simgen/scripts/model_update/tag_pose_frame.py DATASET, or pass "
                "--pose_frame P (dcam_left) / cad_oak_l (oak_l) explicitly.")
        raise ValueError(
            f"dataset at {root} has no {POSE_FRAME_FILE}: an openarm_gripette_simu collector's "
            "dataset from before task N2, most likely in the OAK-era frame. Pass --pose_frame "
            "cad_oak_l (or P) explicitly.")
    return _check(override)


def write_pose_frame(root, frame: str = CURRENT_POSE_FRAME) -> Path:
    """Tag the dataset at `root` with its pose frame."""
    f = Path(root) / POSE_FRAME_FILE
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps({"pose_frame": _check(frame)}) + "\n")
    return f
