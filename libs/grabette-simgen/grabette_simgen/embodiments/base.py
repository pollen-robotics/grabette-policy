"""Embodiment protocol: what the scene builder and executor need from a robot."""
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

import mujoco
import numpy as np
from gripette_sim.camera import FisheyeCamera
from gripette_sim.simulation import GRIPETTE_CAM, GRIPPER_JOINT_NAMES, Simulation

if TYPE_CHECKING:
    from ..episode import EpisodeRecord
    from ..sampling import SceneSample


class Embodiment(Protocol):
    name: str
    base_scene: Path                  # scene XML whose task bodies get stripped
    strip_bodies: tuple[str, ...]
    # Optional (read with getattr default None): gripper root body name and the
    # two finger-tip collision geom names, used by the grasped/released predicates.
    gripper_root_body: str | None
    finger_tip_geoms: tuple[str, str] | None
    # Optional hook `edit_spec(ms: mujoco.MjSpec) -> None`, called by build_scene
    # right after stripping (e.g. to name geoms the base scene leaves unnamed).

    def T_world_L(self, scene: "SceneSample") -> np.ndarray:
        """(4,4) pose of the level frame L in the MuJoCo world."""

    def start_T_world(self, scene: "SceneSample") -> np.ndarray:
        """(4,4) start oak_l pose in the MuJoCo world."""

    def make_sim(self, model: mujoco.MjModel) -> Simulation:
        """Simulation over the model returned by build_scene."""

    def reset(self, sim: Any, scene: "SceneSample") -> None: ...

    def execute(self, sim: Any, plan: Any, record_cb: Any = None, *,
                render: bool = True) -> "EpisodeRecord":
        """Run `plan` at 30 fps, calling `record_cb(k, sim)` after each recorded frame k."""


class ModelSimulation(Simulation):
    """`gripette_sim.Simulation` over an already-compiled MjModel.

    `Simulation.__init__` only takes a scene path, but build_scene's model also
    carries post-compile randomization (lights, camera jitter) that a round trip
    through XML would lose. This mirrors `Simulation.__init__` minus the loading;
    tests/test_floating.py checks the attribute set still matches upstream.
    """

    def __init__(self, model: mujoco.MjModel, *, arm_joint_names: list[str],
                 mimic_joints: dict[str, str] | None = None):
        self.arm_joint_names = list(arm_joint_names)
        self.actuator_names = [*self.arm_joint_names, *GRIPPER_JOINT_NAMES]
        self._mimic_joints = dict(mimic_joints or {})
        self.model = model
        self.data = mujoco.MjData(model)
        self._actuator_ids = {model.actuator(i).name: i for i in range(model.nu)}
        self._actuator_gainprm0 = model.actuator_gainprm.copy()
        self._actuator_biasprm0 = model.actuator_biasprm.copy()
        self._fisheye = FisheyeCamera()
        self._cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, GRIPETTE_CAM)
        self._cam_opt = mujoco.MjvOption()
        self._cam_opt.sitegroup[:] = 0          # hide reference-frame sites in images
        self._renderer = mujoco.Renderer(model, height=self._fisheye.pinhole_height,
                                         width=self._fisheye.pinhole_width)
