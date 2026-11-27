"""Embodiment protocol: what the scene builder and executor need from a robot."""
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np

if TYPE_CHECKING:
    from ..sampling import SceneSample


class Embodiment(Protocol):
    name: str
    base_scene: Path                  # scene XML whose task bodies get stripped
    strip_bodies: tuple[str, ...]
    # Optional (read with getattr default None): gripper root body name and the
    # two finger-tip collision geom names, used by the grasped/released predicates.
    gripper_root_body: str | None
    finger_tip_geoms: tuple[str, str] | None

    def T_world_L(self, scene: "SceneSample") -> np.ndarray:
        """(4,4) pose of the level frame L in the MuJoCo world."""

    def start_T_world(self, scene: "SceneSample") -> np.ndarray:
        """(4,4) start oak_l pose in the MuJoCo world."""

    def reset(self, sim: Any, scene: "SceneSample") -> None: ...

    def execute(self, sim: Any, plan: Any, record_cb: Any) -> Any:
        """Run `plan`, calling `record_cb` per frame; returns an ExecResult."""
