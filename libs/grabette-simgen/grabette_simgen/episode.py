"""Episode record: what an embodiment's `execute` returns, consumed by the writer."""
from dataclasses import dataclass, field

import numpy as np


@dataclass(kw_only=True)
class EpisodeRecord:
    """Per-frame record at `fps`. Poses are the root body `grabette_root` = the rig's pose
    frame (dcam_left / oak_l, `meta["pose_frame"]`), not the wrist camera.

    T_world_root: (N,4,4) root pose in the MuJoCo world.
    T_L_root: (N,4,4) root pose in the level frame L.
    grip_q: (N,2) raw sim [proximal, distal] qpos (rad); the writer maps them to the real convention.
    images: N RGB uint8 (720,960,3) wrist-camera frames; empty when rendering was off.
    arm_q: (N,7) arm joints, or None for the floating gripper.
    """
    T_world_root: np.ndarray
    T_L_root: np.ndarray
    grip_q: np.ndarray
    images: list[np.ndarray] = field(default_factory=list)
    arm_q: np.ndarray | None = None
    fps: int = 30
    seed: int = 0
    meta: dict = field(default_factory=dict)
