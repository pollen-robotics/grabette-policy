"""Embodiment protocol: what the scene builder and executor need from a robot."""
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

import mujoco
import numpy as np
from gripette_sim.simulation import Simulation

if TYPE_CHECKING:
    from ..episode import EpisodeRecord
    from ..sampling import SceneSample


class Embodiment(Protocol):
    name: str
    fps: int                          # control / record rate (replay requires the dataset's to match)
    base_scene: Path                  # scene XML whose task bodies get stripped
    strip_bodies: tuple[str, ...]
    # Optional (read with getattr default None): gripper root body name and the
    # two finger-tip collision geom names, used by the grasped/released predicates (a name
    # may also stand for a pad's convex hulls `name0`, `name1`, ...: scene.tip_geoms).
    gripper_root_body: str | None
    finger_tip_geoms: tuple[str, str] | None
    # Optional: the recording rig (rig.Rig) whose pose frame / scene / intrinsics it uses.
    # Optional hook `edit_spec(ms: mujoco.MjSpec) -> None`, called by build_scene
    # right after stripping (e.g. to name geoms the base scene leaves unnamed).

    def T_world_L(self, scene: "SceneSample") -> np.ndarray:
        """(4,4) pose of the level frame L in the MuJoCo world."""

    def start_T_world(self, scene: "SceneSample") -> np.ndarray:
        """(4,4) start root (pose-frame) pose in the MuJoCo world."""

    def make_sim(self, model: mujoco.MjModel, look: dict | None = None) -> Simulation:
        """Simulation over the model returned by build_scene (`Simulation.from_model`);
        `look`: the episode's from_demos look (RandomizationSample.look), its camera."""

    def reset(self, sim: Any, scene: "SceneSample") -> None: ...

    def execute(self, sim: Any, plan: Any, record_cb: Any = None, *,
                render: bool = True) -> "EpisodeRecord":
        """Run `plan` at 30 fps, calling `record_cb(k, sim)` after each recorded frame k."""
